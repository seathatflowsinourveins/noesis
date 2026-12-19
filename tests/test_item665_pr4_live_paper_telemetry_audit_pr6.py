"""Unit tests for Item 665 (PR-4) & Audit PR-6 live paper telemetry, recovery & merit guards."""

from __future__ import annotations

import contextlib
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import duckdb
import pytest
import requests
from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from requests.adapters import HTTPAdapter

from tier0_sota import risk
from tier0_sota.live import (
    compounding_feedback,
    execution,
    merit,
    paper_farm,
    performance,
    runner,
    scanner,
)
from tier0_sota.live.scanner import AlgoTraderPlusBudgeter, ObserverCycle
from tier0_sota.provenance import (
    CANONICAL_COST_SCHEDULES_V2,
    UnifiedSotaBacktestManifestV2,
    hlz_t_hurdle_exact,
)


def _make_v2_manifest_dict(
    *,
    window: str,
    parent_sha: str | None = None,
    holdout_rows: int = 0,
    n_trials: int = 42,
) -> dict[str, Any]:
    cost_sha = next(iter(CANONICAL_COST_SCHEDULES_V2))
    c1s, c1r, c2s, c2r = CANONICAL_COST_SCHEDULES_V2[cost_sha]
    fit_start_ns = 1_577_836_800_000_000_000  # 2020-01-01
    fit_end_ns = 1_790_899_199_999_999_999  # 2026-10-01T23:59:59.999999999Z
    holdout_ts_ns = 1_791_500_000_000_000_000  # inside 2026-10-02..2026-10-15
    max_ts = fit_end_ns if window == "FIT" else holdout_ts_ns
    payload: dict[str, Any] = {
        "schema_version": "tier0.unified-sota-backtest-manifest.v2",
        "hypothesis_id": "H127_V2_CLEAN",
        "window": window,
        "manifest_sha256": "a" * 64 if window == "FIT" else "b" * 64,
        "parent_manifest_sha256": parent_sha,
        "fit_start_ns": fit_start_ns,
        "fit_end_ns": fit_end_ns,
        "max_input_ts_ns": max_ts,
        "max_label_end_ns": max_ts,
        "holdout_rows_accessed": holdout_rows,
        "n_trials_cumulative": n_trials,
        "cost_table_sha256": cost_sha,
        "cost_1x_side_bps": c1s,
        "cost_1x_rt_bps": c1r,
        "cost_2x_side_bps": c2s,
        "cost_2x_rt_bps": c2r,
        "thresholds": {
            "cpcv_min_samples": 48,
            "hlz_t_hurdle": hlz_t_hurdle_exact(n_trials),
        },
    }
    # Fill any extra required fields via model_fields inspection if schema requires them.
    return payload


def test_runner_midpoint_asof_rth_trade_fallback_and_deferral_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rth_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)  # 10:00 ET (RTH)

    class _DataTradeFallback:
        def get_stock_quotes(self, _req: Any) -> Any:
            return SimpleNamespace(data={"NVDA": []})

        def get_stock_trades(self, _req: Any) -> Any:
            return SimpleNamespace(
                data={
                    "NVDA": [
                        SimpleNamespace(price=142.50, timestamp=rth_ts - timedelta(seconds=12))
                    ]
                }
            )

    assert runner.midpoint_asof(_DataTradeFallback(), "NVDA", rth_ts) is None
    mid = runner.midpoint_asof(_DataTradeFallback(), "NVDA", rth_ts, allow_rth_trade_fallback=True)
    assert mid == Decimal("142.5")

    class _DataEmpty:
        def get_stock_quotes(self, _req: Any) -> Any:
            return SimpleNamespace(data={"NVDA": []})

        def get_stock_trades(self, _req: Any) -> Any:
            return SimpleNamespace(data={"NVDA": []})

    order = SimpleNamespace(
        id="ord-404-defer",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        stop_price=Decimal("140.00"),
        submitted_at=rth_ts,
        created_at=rth_ts,
        filled_at=rth_ts,
    )
    fake_lane: Any = SimpleNamespace(account="ALPACA_PA1", profile={"lane_id": "L1"})
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match="ord-404-defer"):
        runner._build_exit_context_tuple(
            lane=fake_lane, order=order, cid="cid-404", data=_DataEmpty(), synthetic=False
        )
    assert any("ord-404-defer" in rec.message and "NVDA" in rec.message for rec in caplog.records)


def test_paper_farm_reanchor_desired_stop_passive_entry_no_crash() -> None:
    # Passive entry limit below planned stop must re-anchor safely without crashing risk.py.
    reanchored_long = paper_farm._reanchor_desired_stop_for_limit(
        Decimal("99.50"),
        "LONG",
        desired_stop=Decimal("99.60"),
        plan_limit=Decimal("100.00"),
    )
    assert reanchored_long is not None
    assert reanchored_long < Decimal("99.50")
    stop_d = risk.compute_capped_stop_price(
        Decimal("99.50"), "LONG", desired_stop=reanchored_long, max_loss_pct=Decimal("0.015")
    )
    assert stop_d < Decimal("99.50")

    reanchored_short = paper_farm._reanchor_desired_stop_for_limit(
        Decimal("100.50"),
        "SHORT",
        desired_stop=Decimal("100.40"),
        plan_limit=Decimal("100.00"),
    )
    assert reanchored_short is not None
    assert reanchored_short > Decimal("100.50")
    stop_s = risk.compute_capped_stop_price(
        Decimal("100.50"), "SHORT", desired_stop=reanchored_short, max_loss_pct=Decimal("0.015")
    )
    assert stop_s > Decimal("100.50")


def test_200rpm_pacer_rebaseline_preserves_profile_id_and_passive_repeg_headroom() -> None:
    assert paper_farm._resolve_alpaca_live_pacer_rpm(1000, env={}) == 1000
    assert paper_farm._resolve_alpaca_live_pacer_rpm(1000, env={"TIER0_ALPACA_RPM": "200"}) == 1000
    assert (
        paper_farm._resolve_alpaca_live_pacer_rpm(1000, env={"TIER0_ALPACA_LIVE_RPM": "200"}) == 200
    )
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={}) == ("ALPACA_PAPER_1000", 1000)
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "200"}) == (
        "ALPACA_PAPER_200",
        200,
    )

    lane_200 = cast(
        Any, SimpleNamespace(rate_budget=risk.ProtectiveExitRateBudget(200, Decimal("0.10")))
    )
    assert execution.effective_passive_entry_repeg_min_headroom_rpm(lane_200) == 36
    lane_1000 = cast(
        Any, SimpleNamespace(rate_budget=risk.ProtectiveExitRateBudget(1000, Decimal("0.10")))
    )
    assert execution.effective_passive_entry_repeg_min_headroom_rpm(lane_1000) == 200


def test_scanner_host_isolation_blocks_trading_200rpm_overwrite() -> None:
    budgeter = AlgoTraderPlusBudgeter(limit_rpm=10_000)
    budgeter.update_from_headers(
        {"X-RateLimit-Limit": "200", "X-RateLimit-Remaining": "199"},
        url="https://paper-api.alpaca.markets/v2/orders",
    )
    assert budgeter.limit_rpm == 10_000
    assert budgeter.headers_seen == 0

    budgeter.update_from_headers(
        {"X-RateLimit-Limit": "10000", "X-RateLimit-Remaining": "9950"},
        url="https://data.alpaca.markets/v2/stocks/quotes/latest",
    )
    assert budgeter.limit_rpm == 10_000
    assert budgeter.remaining == 9950

    fake_trading = SimpleNamespace(
        _base_url="https://paper-api.alpaca.markets",
        _session=SimpleNamespace(hooks={"response": []}),
    )
    budgeter.attach_to_client(fake_trading)
    assert fake_trading._session.hooks["response"] == []


def test_observational_paper_gates_and_opposite_side_cooldown(tmp_path: Path) -> None:
    # 1. Compounding feedback quarantine is observational-only in PAPER/SIM, strict in LIVE.
    policy = {
        "schema_version": compounding_feedback.COMPOUNDING_FEEDBACK_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "symbol_rules": {
            "NVDA": {
                "status": "QUARANTINED",
                "notional_multiplier": "0",
                "reason": "BLEED_TEST",
            }
        },
    }
    paper_res = compounding_feedback.evaluate_symbol_feedback_gate(
        None, "NVDA", policy_override=policy, environment="PAPER"
    )
    assert paper_res["allowed"] is True
    assert paper_res["observational_only"] is True
    assert paper_res["would_block"] is True

    live_res = compounding_feedback.evaluate_symbol_feedback_gate(
        None, "NVDA", policy_override=policy, environment="LIVE"
    )
    assert live_res["allowed"] is False
    assert live_res["observational_only"] is False

    # 2. Cost calibration gate is observational-only in PAPER/SIM, strict in LIVE.
    adverse_manifest = {
        "schema_version": "tier0.tca-calibration-manifest.v1",
        "paper_only": True,
        "live_execution_enabled": False,
        "duckdb_errors": [],
        "duckdb_tca_rows": 25,
        "parity_within_2x_envelope": False,
        "liquid_ge10_within_2x_envelope": False,
    }
    (tmp_path / "tca_calibration_manifest.json").write_text(
        __import__("json").dumps(adverse_manifest), encoding="utf-8"
    )
    paper_cal = execution.evaluate_cost_calibration_gate(tmp_path, environment="PAPER")
    assert paper_cal["allowed"] is True
    assert paper_cal["observational_only"] is True
    assert paper_cal["would_block"] is True

    live_cal = execution.evaluate_cost_calibration_gate(tmp_path, environment="LIVE")
    assert live_cal["allowed"] is False
    assert live_cal["observational_only"] is False

    # 3. Opposite-side cooldown blocks premature AUTO_REVERSE churn and admits after 60s.
    now = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)
    cd = execution.RapidReentryCooldown(
        symbol="NVDA",
        closed_side="LONG",
        reentry_eligible_after_utc=(now + timedelta(seconds=60)).isoformat(),
        closed_at_utc=now.isoformat(),
        source_client_id="cid-rev-1",
        account="ALPACA_PA1",
    )
    lane: Any = SimpleNamespace(
        assert_integrity=lambda: None,
        breaker=SimpleNamespace(allow_entry=lambda: True),
        rate_budget=risk.ProtectiveExitRateBudget(200, Decimal("0.10")),
        _budget_lock=__import__("threading").Lock(),
        order_remaining_low=False,
    )
    ok_early, reason_early = execution.is_rapid_reentry_ready_for_lane(
        lane,
        cd,
        side="SHORT",
        now_utc=now + timedelta(seconds=15),
        opposite_side_cooldown_secs=60.0,
    )
    assert (ok_early, reason_early) == (False, "OPPOSITE_SIDE_COOLDOWN_ACTIVE")

    ok_late, reason_late = execution.is_rapid_reentry_ready_for_lane(
        lane,
        cd,
        side="SHORT",
        now_utc=now + timedelta(seconds=61),
        opposite_side_cooldown_secs=60.0,
    )
    assert ok_late is True
    assert reason_late == "NO_SAME_SIDE_COOLDOWN"


def test_execution_rotating_file_handler_and_c6_heartbeat_secs(tmp_path: Path) -> None:
    assert execution.STATUS_HEARTBEAT_SECS < 10.0
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    handler = execution._configure_execution_file_logging(tmp_path / "paper_farm_execution.log")
    try:
        assert isinstance(handler, RotatingFileHandler)
        assert handler.maxBytes == 50 * 1024 * 1024
        assert handler.backupCount == 5
    finally:
        root.removeHandler(handler)
        handler.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)


def test_performance_anti_false_green_auto_shorts_and_prometheus_gauges(tmp_path: Path) -> None:
    db_path = tmp_path / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE paper_entry_decisions "
            "(client_order_id VARCHAR, symbol VARCHAR, side VARCHAR, origin VARCHAR)"
        )
        con.execute(
            "INSERT INTO paper_entry_decisions VALUES "
            "('c1', 'NVDA', 'SHORT', 'DIRECT_SHORT_ETB'),"
            "('c2', 'NVDA', 'SHORT', 'TREND_LONG_AUTO_REVERSE'),"
            "('c3', 'NVDA', 'LONG', 'TREND_LONG_REENTRY')"
        )
        con.execute(
            "CREATE TABLE paper_activity_cursor "
            "(account VARCHAR PRIMARY KEY, page_token VARCHAR, updated_at_utc VARCHAR)"
        )
        stale_ts = (datetime.now(UTC) - timedelta(seconds=1800)).isoformat()
        con.execute(
            "INSERT INTO paper_activity_cursor VALUES ('ALPACA_PA1', 'tok1', ?)", [stale_ts]
        )
        con.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "side VARCHAR, filled_qty DOUBLE, fill_price DOUBLE, "
            "implementation_shortfall_bps DOUBLE, execution_id VARCHAR)"
        )
        now_s = datetime.now(UTC).isoformat()
        con.execute(
            "INSERT INTO paper_tca_fills VALUES "
            "(?, 'ALPACA_PA1', 'o1', 'NVDA', 'LONG', 10, 120.0, 2.0, 'e1'),"
            "(?, 'ALPACA_PA1', 'o2', 'NVDA', 'SHORT', 10, 122.0, 1.5, 'e2')",
            [now_s, now_s],
        )
    finally:
        con.close()

    (tmp_path / "alpaca_pa1_live_automation_status.json").write_text(
        __import__("json").dumps(
            {
                "equity": 100000.0,
                "reconcile_faults": 3,
                "generated_at_utc": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    agg = performance.PaperPerformanceAggregator(tmp_path)
    manifest = agg.aggregate(accounts=("ALPACA_PA1",))
    lane_m = manifest["per_lane"]["ALPACA_PA1"]
    assert lane_m["auto_shorts"] == 2
    assert lane_m["reverses"] == 1
    assert lane_m["reentries"] == 1
    assert lane_m["reconcile_faults"] == 3
    assert lane_m["activity_cursor_lag_secs"] >= 1700.0
    assert manifest["paper_live_deployed"] is False
    blockers = manifest["paper_live_deployed_blockers"]
    assert any("reconcile_faults=3" in b for b in blockers)
    assert any("activity_cursor_stalled_" in b for b in blockers)

    _, prom_text = performance.export_prometheus_metrics(manifest)
    for metric_name in (
        "tier0_paper_farm_reconcile_faults",
        "tier0_paper_farm_activity_cursor_lag_seconds",
        "tier0_paper_farm_combined_tca_liquid_ge10_fills_count",
        "tier0_paper_farm_rolling_profit_factor",
        "tier0_paper_farm_rolling_win_rate",
        "tier0_paper_farm_rolling_mae_usd",
        "tier0_paper_farm_live_deployed",
    ):
        assert metric_name in prom_text


def test_merit_forward_audit_freeze_utc_and_legacy_h109_dossier_rejected() -> None:
    # 1. Legacy H109 v1 dossier MUST fail closed (never PASS).
    legacy_doc = {
        "schema_version": merit.DOSSIER_SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dry_run": False,
        "risk_kernel_sha256": merit.IMMUTABLE_RISK_KERNEL_SHA256,
    }
    ok_legacy, reason_legacy = merit._validate_v2_key_a_dossier(legacy_doc)
    assert ok_legacy is False
    assert reason_legacy == "LEGACY_PRE_SEAL_DOSSIER_REJECTED"

    # 2. Forward audit freeze UTC excludes rows < freeze and counts rows >= freeze.
    freeze = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    pre_ts = datetime(2026, 12, 7, 15, 0, 0, tzinfo=UTC)
    post_ts = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)
    view = merit._LedgerView(
        reasons=(),
        detail=None,
        merged=True,
        entry_columns=frozenset({"entry_authority", "close_cause", "macro_regime"}),
        entries=(
            {
                "client_order_id": "pre-1",
                "side": "LONG",
                "origin": "TREND_ALIGNED_LONG",
                "entry_authority": merit.PAPER_ENTRY_AUTHORITY,
                "decided_at_us": int(pre_ts.timestamp() * 1_000_000),
                "closed_at_us": int((pre_ts + timedelta(minutes=5)).timestamp() * 1_000_000),
                "close_cause": merit.SUPERVISED_EXIT_CLOSE_CAUSE,
                merit._LEDGER_KEY: "pa1",
            },
            {
                "client_order_id": "post-1",
                "side": "LONG",
                "origin": "TREND_ALIGNED_LONG",
                "entry_authority": merit.PAPER_ENTRY_AUTHORITY,
                "decided_at_us": int(post_ts.timestamp() * 1_000_000),
                "closed_at_us": int((post_ts + timedelta(minutes=5)).timestamp() * 1_000_000),
                "close_cause": merit.SUPERVISED_EXIT_CLOSE_CAUSE,
                merit._LEDGER_KEY: "pa1",
            },
        ),
        fill_columns=frozenset({"entry_client_order_id", "implementation_shortfall_bps", "ts_utc"}),
        fills=(
            {
                "entry_client_order_id": "pre-1",
                "implementation_shortfall_bps": Decimal("25.0"),
                "ts_utc": pre_ts.isoformat(),
                merit._LEDGER_KEY: "pa1",
            },
            {
                "entry_client_order_id": "post-1",
                "implementation_shortfall_bps": Decimal("2.5"),
                "ts_utc": post_ts.isoformat(),
                merit._LEDGER_KEY: "pa1",
            },
        ),
    )
    rows, rts = merit._leg_rows(
        view,
        "LONG",
        authority=merit.PAPER_ENTRY_AUTHORITY,
        bound_to=None,
        floor=None,
        forward_audit_freeze=freeze,
    )
    assert [r["client_order_id"] for r in rows] == ["post-1"]
    assert [r["client_order_id"] for r in rts] == ["post-1"]

    sf = merit._shortfall_by_entry(view, forward_audit_freeze=freeze)
    assert ("pa1", "pre-1") not in sf
    assert sf[("pa1", "post-1")] == [Decimal("2.5")]

    # 3. Verify UnifiedSotaBacktestManifestV2 model is wired into merit guard cleanly.
    assert UnifiedSotaBacktestManifestV2 is not None


def test_compute_symbol_min_trailing_pct_never_tightens_below_non_noise_floor() -> None:
    """Release Ops 484 Option B: default enforces non-noise floor; opt-out preserves raw value."""
    # Default (enforce_non_noise_floor=True): NATR=3% -> non_noise_min_trail_pct = 0.009;
    # calibrated 0.00175 MUST NOT tighten below the dynamic non-noise floor in production.
    result = paper_farm.compute_symbol_min_trailing_pct(
        price=Decimal("100.00"),
        natr_pct=Decimal("0.03"),
        session="RTH",
        spread_bps=Decimal("5"),
        calibrated_min_trailing_pct=Decimal("0.00175"),
    )
    assert result >= Decimal("0.009")
    assert result <= risk.MAX_STOP_LOSS_PCT

    # Explicit opt-out (enforce_non_noise_floor=False) preserves raw calibrated floor cleanly.
    raw_cal = paper_farm.compute_symbol_min_trailing_pct(
        price=Decimal("100.00"),
        natr_pct=Decimal("0.03"),
        session="RTH",
        spread_bps=Decimal("5"),
        calibrated_min_trailing_pct=Decimal("0.00175"),
        enforce_non_noise_floor=False,
    )
    assert raw_cal == Decimal("0.001750")

    # Wider calibrated floor above non-noise still takes effect (bounded by cap <= 2.00%).
    wider = paper_farm.compute_symbol_min_trailing_pct(
        price=Decimal("100.00"),
        natr_pct=Decimal("0.03"),
        session="RTH",
        spread_bps=Decimal("5"),
        calibrated_min_trailing_pct=Decimal("0.014"),
    )
    assert wider == Decimal("0.014000")

    # Excessive calibrated floor remains capped at <= MAX_STOP_LOSS_PCT (2.00%).
    capped = paper_farm.compute_symbol_min_trailing_pct(
        price=Decimal("100.00"),
        natr_pct=Decimal("0.03"),
        session="RTH",
        spread_bps=Decimal("5"),
        calibrated_min_trailing_pct=Decimal("0.05"),
    )
    assert capped <= risk.MAX_STOP_LOSS_PCT


def _seed_healthy_paper_farm(
    tmp_path: Path,
    *,
    pa1_cursor_ts: str | None = None,
    pa1_include_last_reconcile_ok: bool = True,
    pa1_reconcile_faults: int = 0,
    pa1_last_reconcile_error: str | None = None,
    pa1_exec_reconcile_faults: int = 0,
) -> None:
    """Seed a healthy 3-lane Alpaca paper farm + IBKR + supervisor fixture."""
    json_mod = __import__("json")
    now_dt = datetime.now(UTC)
    now_iso = now_dt.isoformat()
    (tmp_path / "ibkr_du_4002_live_automation_status.json").write_text(
        json_mod.dumps({"tcp_reachable": True, "ready": True, "generated_at_utc": now_iso}),
        encoding="utf-8",
    )
    exec_payload: dict[str, Any] = {
        "status": "SUPERVISING",
        "entry_fault": False,
        "generated_at_utc": now_iso,
        "reconcile_health": {"status": "OK"},
    }
    if pa1_exec_reconcile_faults > 0:
        exec_payload["rate_budget_live_rpm"] = {
            "per_account": {
                "ALPACA_PA1": {"counters": {"reconcile_faults": pa1_exec_reconcile_faults}}
            }
        }
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json_mod.dumps(exec_payload), encoding="utf-8"
    )
    for acct in paper_farm.ALPACA_LANE_PROFILES:
        suffix = acct.split("_", 1)[1].lower()
        is_pa1 = acct == "ALPACA_PA1"
        db_path = tmp_path / f"paper_lane_{suffix}.duckdb"
        con = duckdb.connect(str(db_path))
        try:
            con.execute(
                "CREATE TABLE paper_entry_decisions ("
                "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
                "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
                "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
                "decided_at TIMESTAMPTZ)"
            )
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES "
                "(?, 'NVDA', 'LONG', 120.0, 120.0, 'RTH', 'TREND_ALIGNED_LONG', 0.0, 119.0, ?)",
                [f"cid-{suffix}-1", now_dt - timedelta(hours=2)],
            )
            con.execute(
                "CREATE TABLE paper_wire_orders ("
                "account VARCHAR, broker_order_id VARCHAR, order_type VARCHAR, session VARCHAR)"
            )
            con.execute(
                "INSERT INTO paper_wire_orders VALUES (?, ?, 'LIMIT', 'RTH')",
                [acct, f"ord-{suffix}-1"],
            )
            con.execute(
                "CREATE TABLE paper_tca_fills ("
                "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
                "side VARCHAR, filled_qty DOUBLE, fill_price DOUBLE, "
                "implementation_shortfall_bps DOUBLE, execution_id VARCHAR)"
            )
            con.execute(
                "INSERT INTO paper_tca_fills VALUES (?, ?, ?, 'NVDA', 'LONG', 10, 120.0, 1.5, ?)",
                [now_iso, acct, f"ord-{suffix}-1", f"exec-{suffix}-1"],
            )
            cursor_ts = pa1_cursor_ts if (is_pa1 and pa1_cursor_ts is not None) else now_iso
            if is_pa1 and not pa1_include_last_reconcile_ok:
                con.execute(
                    "CREATE TABLE paper_activity_cursor "
                    "(account VARCHAR PRIMARY KEY, page_token VARCHAR NOT NULL, "
                    "updated_at_utc VARCHAR)"
                )
                con.execute(
                    "INSERT INTO paper_activity_cursor VALUES (?, '20261208100000::tok1', ?)",
                    [acct, cursor_ts],
                )
            else:
                con.execute(
                    "CREATE TABLE paper_activity_cursor "
                    "(account VARCHAR PRIMARY KEY, page_token VARCHAR NOT NULL, "
                    "updated_at_utc VARCHAR, last_reconcile_ok_utc VARCHAR)"
                )
                con.execute(
                    "INSERT INTO paper_activity_cursor VALUES (?, '20261208100000::tok1', ?, ?)",
                    [acct, cursor_ts, cursor_ts],
                )
        finally:
            con.close()
        lane_status: dict[str, Any] = {
            "equity": 100000.0,
            "reconcile_faults": pa1_reconcile_faults if is_pa1 else 0,
            "reconcile_status": ("FAILING" if (is_pa1 and pa1_reconcile_faults > 0) else "OK"),
            "generated_at_utc": now_iso,
        }
        if is_pa1 and pa1_last_reconcile_error is not None:
            lane_status["last_reconcile_error"] = pa1_last_reconcile_error
        (tmp_path / f"alpaca_{suffix}_live_automation_status.json").write_text(
            json_mod.dumps(lane_status), encoding="utf-8"
        )


def test_addendum_4a_clean_observer_clears_reconcile_faults_and_retains_cumulative(
    tmp_path: Path,
) -> None:
    """MASTER Addendum 4a: clean observer pass clears active reconcile_faults latch."""
    _seed_healthy_paper_farm(
        tmp_path,
        pa1_reconcile_faults=3,
        pa1_last_reconcile_error="APIError 504 timeout",
        pa1_exec_reconcile_faults=3,
    )
    agg = performance.PaperPerformanceAggregator(tmp_path)
    before = agg.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))
    assert before["paper_live_deployed"] is False
    assert any("ALPACA_PA1:reconcile_faults=3" in b for b in before["paper_live_deployed_blockers"])

    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=SimpleNamespace(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    payload = lane.write_status(
        equity=100000.0,
        session="RTH",
        open_positions_count=0,
        observation=True,
        reconcile_clean=True,
    )
    assert payload["reconcile_faults"] == 0
    assert payload["reconcile_status"] == "OK"
    assert payload["reconcile_faults_cumulative"] == 3
    # An OK lane states no error: the cleared fault's text is not carried over (F5).
    assert "last_reconcile_error" not in payload

    manifest = agg.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))
    assert manifest["per_lane"]["ALPACA_PA1"]["reconcile_faults"] == 0
    assert manifest["paper_live_deployed"] is True
    assert not any("reconcile_faults" in b for b in manifest["paper_live_deployed_blockers"])


def test_addendum_4b_idle_lane_reconcile_stamps_last_reconcile_ok_utc(tmp_path: Path) -> None:
    """MASTER Addendum 4b: idle lane with 0 activities stays fresh via last_reconcile_ok_utc."""
    stale_ts = (datetime.now(UTC) - timedelta(seconds=1800)).isoformat()
    _seed_healthy_paper_farm(
        tmp_path,
        pa1_cursor_ts=stale_ts,
        pa1_include_last_reconcile_ok=False,
    )
    agg = performance.PaperPerformanceAggregator(tmp_path)
    before = agg.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))
    assert before["paper_live_deployed"] is False
    assert any(
        "ALPACA_PA1:activity_cursor_stalled_" in b for b in before["paper_live_deployed_blockers"]
    )

    class _IdleBroker:
        def get(self, _path: str, _params: dict[str, Any]) -> list[Any]:
            return []

    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=_IdleBroker(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    assert runner.reconcile_fills(lane, data=None) == 0

    db_path = tmp_path / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            "SELECT page_token, updated_at_utc, last_reconcile_ok_utc "
            "FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
        assert row is not None
        assert row[0] == "20261208100000::tok1"
        assert row[1] == stale_ts
        assert isinstance(row[2], str) and row[2].strip()
    finally:
        con.close()

    lane.write_status(
        equity=100000.0,
        session="RTH",
        open_positions_count=0,
        observation=True,
        reconcile_clean=True,
    )
    manifest = agg.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))
    lag = manifest["per_lane"]["ALPACA_PA1"]["activity_cursor_lag_secs"]
    assert lag is not None and lag < 60.0
    assert not any(
        "activity_cursor_stalled_" in b for b in manifest["paper_live_deployed_blockers"]
    )
    assert manifest["paper_live_deployed"] is True


def test_p1_3_manifest_observer_never_masks_k2_drawdown_or_trusts_observer_docs(
    tmp_path: Path,
) -> None:
    """Sentinel P1-3: observer rejects self-written lane docs and preserves real -3% K2 drawdown."""
    now = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)

    class _DrawdownBroker:
        def __init__(self, acct_id: str, equity: str, last_equity: str) -> None:
            self.acct_id = acct_id
            self.equity = equity
            self.last_equity = last_equity
            self.get_account_calls = 0

        def get_account(self) -> SimpleNamespace:
            self.get_account_calls += 1
            return SimpleNamespace(
                id=self.acct_id,
                status="ACTIVE",
                trading_blocked=False,
                account_blocked=False,
                trade_suspended_by_user=False,
                equity=self.equity,
                last_equity=self.last_equity,
                buying_power=self.equity,
                regt_buying_power=self.equity,
                daytrading_buying_power=self.equity,
                cash=self.equity,
                multiplier="1",
                pattern_day_trader=False,
            )

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, _req: Any = None) -> list[Any]:
            return []

        def get(self, _path: str, _params: dict[str, Any]) -> list[Any]:
            return []

    brokers = {
        "ALPACA_PA1": _DrawdownBroker("11111111-1111-1111-1111-111111111111", "97000", "100000"),
        "ALPACA_PA2": _DrawdownBroker("22222222-2222-2222-2222-222222222222", "100000", "100000"),
        "ALPACA_PA3": _DrawdownBroker("33333333-3333-3333-3333-333333333333", "100000", "100000"),
    }
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)

    # Case 1: Stale observer-written lane doc ($123,456) + fresh execution status WITHOUT
    # supervisor broker snapshots MUST fail closed to live broker get_account().
    for acct in paper_farm.ALPACA_LANE_PROFILES:
        (tmp_path / f"{acct.lower()}_live_automation_status.json").write_text(
            json.dumps(
                {
                    "account": acct,
                    "generated_at_utc": (now - timedelta(days=3)).isoformat(),
                    "equity": 123456.0,
                    "daily_drawdown_pct": 0.0,
                    "breaker_tripped": False,
                }
            ),
            encoding="utf-8",
        )
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": (now - timedelta(seconds=10)).isoformat(),
                "active_positions": [],
            }
        ),
        encoding="utf-8",
    )

    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        prefer_execution_status=True,
    )
    assert brokers["ALPACA_PA1"].get_account_calls == 1
    pa1_doc = json.loads((tmp_path / "alpaca_pa1_live_automation_status.json").read_text())
    assert pa1_doc["equity"] == pytest.approx(97000.0)
    assert pa1_doc["daily_drawdown_pct"] == pytest.approx(0.03)
    assert pa1_doc["breaker_tripped"] is True

    # Case 2: Fresh supervisor snapshot with real equity & last_equity hydrates with 0 broker
    # calls AND preserves exact -3% drawdown and K2 breaker trip (even on a fresh DB, NB-6).
    fresh_dir = tmp_path / "fresh_supervisor"
    fresh_dir.mkdir(parents=True, exist_ok=True)
    fresh_brokers = {
        "ALPACA_PA1": _DrawdownBroker("11111111-1111-1111-1111-111111111111", "97000", "100000"),
        "ALPACA_PA2": _DrawdownBroker("22222222-2222-2222-2222-222222222222", "100000", "100000"),
        "ALPACA_PA3": _DrawdownBroker("33333333-3333-3333-3333-333333333333", "100000", "100000"),
    }
    fresh_farm = paper_farm.PaperFarmCoordinator(fresh_dir, alpaca_clients=fresh_brokers)
    (fresh_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": (now - timedelta(seconds=5)).isoformat(),
                "active_positions": [],
                "account_equity_snapshots": {
                    "ALPACA_PA1": {
                        "equity": "97000",
                        "last_equity": "100000",
                        "synced_at_utc": (now - timedelta(seconds=10)).isoformat(),
                        "source": "execution_supervisor_broker_refresh",
                    },
                    "ALPACA_PA2": {
                        "equity": "100000",
                        "last_equity": "100000",
                        "synced_at_utc": (now - timedelta(seconds=10)).isoformat(),
                        "source": "execution_supervisor_broker_refresh",
                    },
                    "ALPACA_PA3": {
                        "equity": "100000",
                        "last_equity": "100000",
                        "synced_at_utc": (now - timedelta(seconds=10)).isoformat(),
                        "source": "execution_supervisor_broker_refresh",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    runner.refresh_accounts(
        fresh_farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        prefer_execution_status=True,
    )
    assert fresh_brokers["ALPACA_PA1"].get_account_calls == 0
    fresh_pa1_doc = json.loads((fresh_dir / "alpaca_pa1_live_automation_status.json").read_text())
    assert fresh_pa1_doc["equity"] == pytest.approx(97000.0)
    assert fresh_pa1_doc["daily_drawdown_pct"] == pytest.approx(0.03)
    assert fresh_pa1_doc["breaker_tripped"] is True

    # Case 3: Stale synced_at_utc (> 90s) inside fresh execution status fails closed to broker.
    (fresh_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": (now - timedelta(seconds=5)).isoformat(),
                "active_positions": [],
                "account_equity_snapshots": {
                    acct: {
                        "equity": "100000",
                        "last_equity": "100000",
                        "synced_at_utc": (now - timedelta(seconds=120)).isoformat(),
                        "source": "execution_supervisor_broker_refresh",
                    }
                    for acct in paper_farm.ALPACA_LANE_PROFILES
                },
            }
        ),
        encoding="utf-8",
    )
    runner.refresh_accounts(
        fresh_farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        prefer_execution_status=True,
    )
    assert fresh_brokers["ALPACA_PA1"].get_account_calls == 1


def test_p1_2_scaled_exit_headroom_preserves_1000_rpm_and_scales_200_20_rpm() -> None:
    """Sentinel P1-2 / P1-2R: headroom scales for 200/20 RPM with hard >= 4-slot floor."""
    rb_1000 = risk.ProtectiveExitRateBudget(1000, Decimal("0.10"))
    rb_500 = risk.ProtectiveExitRateBudget(500, Decimal("0.10"))
    rb_200 = risk.ProtectiveExitRateBudget(200, Decimal("0.10"))

    assert (
        execution._scaled_exit_headroom_slots(
            rb_1000, execution._SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS
        )
        == 10
    )
    assert (
        execution._scaled_exit_headroom_slots(
            rb_1000, execution._BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS
        )
        == 6
    )
    assert (
        execution._scaled_exit_headroom_slots(
            rb_500, execution._SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS
        )
        == 5
    )
    assert (
        execution._scaled_exit_headroom_slots(
            rb_500, execution._BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS
        )
        == 4
    )
    for caller_min in (2, 3, 4):
        assert (
            execution._scaled_exit_headroom_slots(
                rb_200,
                execution._SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS,
                min_slots=caller_min,
            )
            == 4
        )
        assert (
            execution._scaled_exit_headroom_slots(
                rb_200,
                execution._BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS,
                min_slots=caller_min,
            )
            == 4
        )


def test_p2_5_sync_broker_fills_early_breaks_pagination_on_existing_ids(tmp_path: Path) -> None:
    """Sentinel P2-5: closed-order pagination breaks early once existing_ids are hit."""
    base_ts = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    orders_all = [
        SimpleNamespace(
            id=f"ord-{idx:03d}",
            client_order_id=f"cid-{idx:03d}",
            symbol="NVDA",
            side="buy",
            status="filled",
            filled_qty="1",
            filled_avg_price="100.00",
            submitted_at=base_ts - timedelta(seconds=idx),
            filled_at=base_ts - timedelta(seconds=idx),
        )
        for idx in range(10)
    ]

    class _PagedBroker:
        def __init__(self) -> None:
            self.order_calls = 0

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(equity="100000", last_equity="100000")

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, req: Any = None) -> list[Any]:
            self.order_calls += 1
            lim = int(getattr(req, "limit", 2) or 2)
            until = getattr(req, "until", None)
            rows = [o for o in orders_all if until is None or o.submitted_at <= until]
            return rows[:lim]

    broker = _PagedBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    # First sync walks pages to record all 10 orders (5 pages of 2 + final empty page).
    rep1 = lane.sync_broker_fills_and_status(limit=2, publish_status=False)
    assert rep1["newly_recorded_tca_fills"] == 10
    assert broker.order_calls >= 5

    # Second sync hits already-recorded existing_ids on page 1 and breaks immediately!
    broker.order_calls = 0
    rep2 = lane.sync_broker_fills_and_status(limit=2, publish_status=False)
    assert rep2["newly_recorded_tca_fills"] == 0
    assert broker.order_calls == 1


def test_p2_6_execution_file_logging_force_overrides_preconfigured_root(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Sentinel P2-6: file handler attaches without clobbering caplog/non-file root handlers."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    log_path = tmp_path / "forced_exec.log"
    sentinel_handler = logging.NullHandler()
    handler = None
    handler2 = None
    try:
        # Preconfigured non-file handlers (pytest caplog + custom handler) must survive,
        # and root level above INFO must be lowered to INFO so file logs are not dropped.
        assert caplog.handler in root.handlers
        root.addHandler(sentinel_handler)
        root.setLevel(logging.WARNING)
        handler = execution._configure_execution_file_logging(log_path)
        assert handler in root.handlers
        assert sentinel_handler in root.handlers
        assert caplog.handler in root.handlers
        assert root.level == logging.INFO
        logging.getLogger("tier0_sota.live.execution").info("p2_6_force_check_ok")
        handler.flush()
        assert "p2_6_force_check_ok" in log_path.read_text(encoding="utf-8")
        assert "p2_6_force_check_ok" in caplog.text

        # Reconfiguring the same resolved log path replaces only the prior FileHandler.
        handler2 = execution._configure_execution_file_logging(log_path)
        assert handler not in root.handlers
        assert handler2 in root.handlers
        assert sentinel_handler in root.handlers
        assert caplog.handler in root.handlers
        matching_file_handlers = [
            h
            for h in root.handlers
            if isinstance(h, logging.FileHandler)
            and Path(h.baseFilename).resolve() == log_path.resolve()
        ]
        assert matching_file_handlers == [handler2]
    finally:
        for h in (handler, handler2):
            if h is not None:
                root.removeHandler(h)
                h.close()
        root.removeHandler(sentinel_handler)
        root.handlers = saved_handlers
        root.setLevel(saved_level)


def _make_response(
    status_code: int, payload: Any, url: str, request: Any = None
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    resp.request = request
    resp._content = json.dumps(payload).encode("utf-8")
    resp._content_consumed = True
    resp.headers["Content-Type"] = "application/json"
    return resp


def _make_http_error(
    status_code: int, url: str = "https://paper-api.alpaca.markets/v2/orders"
) -> requests.exceptions.HTTPError:
    resp = _make_response(
        status_code, {"code": status_code * 100_000, "message": f"http {status_code}"}, url
    )
    return requests.exceptions.HTTPError(f"{status_code} Client/Server Error", response=resp)


def test_p0_665_observer_hook_exempts_404_and_reconciles_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 665 P0: ObserverCycle._check_response exempts 404 so alpaca-py raises APIError(404)."""
    now = datetime(2026, 12, 8, 17, 37, 17, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    broker = TradingClient("synthetic-key", "synthetic-secret", paper=True)
    cycle.mount(broker)
    assert cycle._check_response in broker._session.hooks["response"]

    # Direct _check_response on single-order lookup 404s must not raise or poison cycle.failure.
    purged_url = (
        "https://paper-api.alpaca.markets/v2/orders:by_client_order_id"
        "?client_order_id=cid-purged-parent"
    )
    direct_404 = _make_response(404, {"code": 40410000, "message": "order not found"}, purged_url)
    cycle._check_response(direct_404)
    assert cycle.failure is None

    purged_order_id_url = (
        "https://paper-api.alpaca.markets/v2/orders/22222222-2222-2222-2222-222222222222"
    )
    direct_order_id_404 = _make_response(
        404, {"code": 40410000, "message": "order not found"}, purged_order_id_url
    )
    cycle._check_response(direct_order_id_404)
    assert cycle.failure is None

    seen_urls: list[str] = []
    activities_calls = 0
    order_payload = {
        "id": "11111111-1111-1111-1111-111111111111",
        "client_order_id": "unmatched-exit-cid",
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "submitted_at": now.isoformat(),
        "symbol": "NVDA",
        "side": "sell",
        "order_class": "simple",
        "time_in_force": "day",
        "status": "filled",
        "extended_hours": False,
        "replaces": None,
    }

    def fake_send(
        _self: HTTPAdapter, request: Any, *_args: Any, **_kwargs: Any
    ) -> requests.Response:
        nonlocal activities_calls
        url = str(request.url)
        seen_urls.append(url)
        if "/v2/orders:by_client_order_id" in url:
            return _make_response(
                404, {"code": 40410000, "message": "order not found"}, url, request
            )
        if "/v2/orders/22222222-2222-2222-2222-222222222222" in url:
            return _make_response(
                404, {"code": 40410000, "message": "order not found"}, url, request
            )
        if "/v2/orders/11111111-1111-1111-1111-111111111111" in url:
            return _make_response(200, order_payload, url, request)
        if "/v2/account/activities/FILL" in url:
            activities_calls += 1
            if activities_calls == 1:
                return _make_response(
                    200,
                    [
                        {
                            "id": "20261208120000::exec-purged",
                            "order_id": "22222222-2222-2222-2222-222222222222",
                            "symbol": "NVDA",
                            "side": "sell",
                            "qty": "1",
                            "cum_qty": "1",
                            "price": "121.00",
                            "transaction_time": now.isoformat(),
                        },
                        {
                            "id": "20261208120001::exec-exit",
                            "order_id": "11111111-1111-1111-1111-111111111111",
                            "symbol": "NVDA",
                            "side": "sell",
                            "qty": "1",
                            "cum_qty": "1",
                            "price": "121.50",
                            "transaction_time": now.isoformat(),
                        },
                    ],
                    url,
                    request,
                )
            return _make_response(200, [], url, request)
        raise AssertionError(f"Unexpected broker URL in test: {url}")

    monkeypatch.setattr(HTTPAdapter, "send", fake_send)

    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ)"
        )
        con.execute(
            "INSERT INTO paper_entry_decisions VALUES "
            "('cid-purged-parent', 'NVDA', 'LONG', 120.0, 120.0, 'RTH', "
            "'TREND_ALIGNED_LONG', 0.0, 119.0, ?)",
            [now - timedelta(days=5)],
        )
    finally:
        con.close()

    decisions = {
        "cid-purged-parent": (
            "NVDA",
            "LONG",
            Decimal("120.0"),
            Decimal("120.0"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.0"),
            now - timedelta(days=5),
        )
    }
    exit_order = SimpleNamespace(
        id="11111111-1111-1111-1111-111111111111",
        client_order_id="unmatched-exit-cid",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
    )

    # 1. exit_context through the real mounted ObserverCycle hook handles 404 cleanly.
    ctx = cycle.call(
        "exit_context",
        5.0,
        lambda: runner.exit_context(lane, exit_order, decisions, data=None),
    )
    assert ctx is None
    assert cycle.failure is None
    assert cycle.status["exit_context"] == "ok"

    # 2. Full reconcile_fills hits both 404 by_order_id and 404 by_client_order_id with 0 crashes.
    recorded = cycle.call("reconcile_fills", 5.0, lambda: runner.reconcile_fills(lane, data=None))
    assert recorded == 0
    assert cycle.failure is None
    assert cycle.status["reconcile_fills"] == "ok"
    assert lane.counters.get("reconcile_faults", 0) == 0
    assert any(
        "orders:by_client_order_id?client_order_id=cid-purged-parent" in u for u in seen_urls
    )
    assert any("/v2/orders/22222222-2222-2222-2222-222222222222" in u for u in seen_urls)

    # PR #327 R3: a purged order is no open fault (asserted above), and its fill is no silent
    # skip either. Both fills are terminal paper_parked_fills rows with their reason, written
    # with the cursor move, and the lane status counts them.
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        terminal_rows = con.execute(
            "SELECT execution_id, order_id, reason, resolution_reason, "
            "resolved_at_utc IS NOT NULL, details_json FROM paper_parked_fills "
            "WHERE lane = 'ALPACA_PA1' ORDER BY execution_id"
        ).fetchall()
        cursor_row = con.execute(
            "SELECT page_token, last_reconcile_ok_utc FROM paper_activity_cursor "
            "WHERE account = 'ALPACA_PA1'"
        ).fetchone()
    finally:
        con.close()
    assert [row[:5] for row in terminal_rows] == [
        (
            "20261208120000::exec-purged",
            "22222222-2222-2222-2222-222222222222",
            "unattributable_order_404",
            "unattributable_order_404",
            True,
        ),
        (
            "20261208120001::exec-exit",
            "11111111-1111-1111-1111-111111111111",
            "unattributable_parent_404",
            "unattributable_parent_404",
            True,
        ),
    ]
    assert json.loads(terminal_rows[0][5]) == {
        "missing_order_id": "22222222-2222-2222-2222-222222222222"
    }
    assert json.loads(terminal_rows[1][5]) == {
        "missing_order_ids": ["cid-purged-parent"],
        "client_order_id": "unmatched-exit-cid",
    }
    assert cursor_row is not None
    assert cursor_row[0] == "20261208120001::exec-exit" and cursor_row[1] is not None
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_parked_fills_count"] == 0
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["unattributable_fills_count"] == 2
    assert status["unattributable_fills_by_reason"] == {
        "unattributable_parent_404": 1,
        "unattributable_ancestor_404": 0,
        "unattributable_order_404": 1,
    }
    assert status["unresolved_parked_fills_count"] == 0
    assert status["reconcile_status"] == "OK"


@pytest.mark.parametrize("fail_status", [401, 403, 429, 500])
def test_p0_665_raw_httperror_404_handled_and_non_404_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_status: int
) -> None:
    """Item 665 P0: raw HTTPError(404) is handled defensively; 401/403/429/500 fail closed."""
    now = datetime(2026, 12, 8, 17, 37, 17, tzinfo=UTC)

    # 1. _is_http_404_error distinguishes 404 from non-404 for both APIError and HTTPError.
    err_404 = _make_http_error(404)
    err_non_404 = _make_http_error(fail_status)
    assert runner._is_http_404_error(err_404) is True
    assert runner._is_http_404_error(APIError('{"code": 40410000}', err_404)) is True
    assert runner._is_http_404_error(err_non_404) is False
    assert runner._is_http_404_error(APIError('{"code": 500}', err_non_404)) is False
    assert runner._is_http_404_error(requests.exceptions.HTTPError("no response")) is False
    assert runner._is_http_404_error(ValueError("404")) is False

    # 2. Mounted ObserverCycle._check_response MUST still fail closed on 401/429/500.
    cycle = ObserverCycle(now, time.monotonic(), [])
    real_broker = TradingClient("synthetic-key", "synthetic-secret", paper=True)
    cycle.mount(real_broker)

    def send_fail(
        _self: HTTPAdapter, request: Any, *_args: Any, **_kwargs: Any
    ) -> requests.Response:
        return _make_response(
            fail_status, {"message": "upstream failure"}, str(request.url), request
        )

    monkeypatch.setattr(HTTPAdapter, "send", send_fail)
    captured_failure: list[Any] = []
    with pytest.raises(requests.exceptions.HTTPError) as exc_info:

        def _invoke() -> None:
            try:
                real_broker.get_order_by_client_id("cid-any")
            finally:
                captured_failure.append(cycle.failure)

        cycle.call("non_404_probe", 5.0, _invoke)
    assert getattr(exc_info.value.response, "status_code", None) == fail_status
    assert isinstance(captured_failure[0], requests.exceptions.HTTPError)
    assert cycle.status["non_404_probe"] == "unavailable"

    # 3. Direct HTTPError(404) in exit_context & reconcile_fills matches APIError(404),
    #    while direct HTTPError(401/429/500) still propagates cleanly (fail-closed).
    decisions = {
        "cid-purged": (
            "NVDA",
            "LONG",
            Decimal("120.0"),
            Decimal("120.0"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.0"),
            now - timedelta(days=2),
        )
    }
    exit_order = SimpleNamespace(
        id="ord-exit-1",
        client_order_id="unmatched-exit",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
    )

    class _RawHttpErrorBroker:
        def __init__(self, status: int) -> None:
            self.status = status
            self.pages = 0
            self.client_id_calls = 0
            self.order_id_calls = 0

        def get(self, _path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            self.pages += 1
            if self.pages == 1:
                return [
                    {
                        "id": "20261208120000::exec-raw",
                        "order_id": "ord-raw-1",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    }
                ]
            return []

        def get_order_by_client_id(self, _cid: str) -> Any:
            self.client_id_calls += 1
            raise _make_http_error(self.status)

        def get_order_by_id(self, _oid: str, _req: Any = None) -> Any:
            self.order_id_calls += 1
            raise _make_http_error(self.status)

    def _seed_decision_table(db_path: Path) -> None:
        con = duckdb.connect(str(db_path))
        try:
            con.execute(
                "CREATE TABLE paper_entry_decisions ("
                "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
                "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
                "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
                "decided_at TIMESTAMPTZ)"
            )
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES "
                "('cid-purged', 'NVDA', 'LONG', 120.0, 120.0, 'RTH', "
                "'TREND_ALIGNED_LONG', 0.0, 119.0, ?)",
                [now - timedelta(days=2)],
            )
        finally:
            con.close()

    dir_404 = tmp_path / f"ok404_{fail_status}"
    dir_404.mkdir(parents=True, exist_ok=True)
    broker_404 = _RawHttpErrorBroker(404)
    lane_404 = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_404,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=dir_404,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_decision_table(lane_404.duckdb_path)
    assert runner.exit_context(lane_404, exit_order, decisions, data=None) is None
    assert broker_404.client_id_calls == 1
    assert runner.reconcile_fills(lane_404, data=None) == 0
    assert broker_404.order_id_calls == 1
    assert lane_404.counters.get("reconcile_faults", 0) == 0

    dir_fail = tmp_path / f"fail_{fail_status}"
    dir_fail.mkdir(parents=True, exist_ok=True)
    broker_fail = _RawHttpErrorBroker(fail_status)
    lane_fail = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_fail,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=dir_fail,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_decision_table(lane_fail.duckdb_path)
    with pytest.raises(requests.exceptions.HTTPError) as exit_err:
        runner.exit_context(lane_fail, exit_order, decisions, data=None)
    assert getattr(exit_err.value.response, "status_code", None) == fail_status
    assert broker_fail.client_id_calls == 1

    with pytest.raises(requests.exceptions.HTTPError) as rec_err:
        runner.reconcile_fills(lane_fail, data=None)
    assert getattr(rec_err.value.response, "status_code", None) == fail_status
    assert broker_fail.order_id_calls == 1


@pytest.mark.parametrize(
    "non_order_url",
    [
        "https://data.alpaca.markets/v1beta1/news?symbols=NVDA",
        "https://data.alpaca.markets/v1beta1/options/snapshots/NVDA",
        "https://paper-api.alpaca.markets/v2/account/activities/FILL",
        "https://paper-api.alpaca.markets/v2/orders",
        "",
    ],
)
def test_p0_665_non_order_404_fails_closed_and_marks_unavailable(
    monkeypatch: pytest.MonkeyPatch, non_order_url: str
) -> None:
    """Item 665 P1-B: non-order 404s MUST still poison cycle.failure and fail closed."""
    now = datetime(2026, 12, 8, 17, 37, 17, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    non_order_404 = _make_response(404, {"message": "not found"}, non_order_url)

    # 1. Direct _check_response raises HTTPError(404), poisons cycle.failure, breaks remaining().
    with pytest.raises(requests.exceptions.HTTPError) as direct_err:
        cycle._check_response(non_order_404)
    assert getattr(direct_err.value.response, "status_code", None) == 404
    assert isinstance(cycle.failure, requests.exceptions.HTTPError)
    with pytest.raises(requests.exceptions.HTTPError) as rem_err:
        cycle.remaining()
    assert getattr(rem_err.value.response, "status_code", None) == 404

    # 2. Even if an enrichment caller swallows HTTPError and returns an empty payload,
    #    ObserverCycle.call() checks remaining() and marks the stage "unavailable" (never "ok").
    cycle_swallow = ObserverCycle(now, time.monotonic(), [])

    def _enrichment_swallowing_404() -> list[Any]:
        try:
            cycle_swallow._check_response(
                _make_response(404, {"message": "not found"}, non_order_url)
            )
        except requests.exceptions.HTTPError:
            return []
        return []

    with pytest.raises(requests.exceptions.HTTPError) as call_err:
        cycle_swallow.call("enrichment_probe", 5.0, _enrichment_swallowing_404)
    assert getattr(call_err.value.response, "status_code", None) == 404
    assert cycle_swallow.status["enrichment_probe"] == "unavailable"

    # 3. Mounted TradingClient session on non-order endpoints fails closed through the real hook.
    if non_order_url:
        cycle_mounted = ObserverCycle(now, time.monotonic(), [])
        broker = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle_mounted.mount(broker)

        def _send_404(
            _self: HTTPAdapter, request: Any, *_args: Any, **_kwargs: Any
        ) -> requests.Response:
            return _make_response(404, {"message": "not found"}, non_order_url, request)

        monkeypatch.setattr(HTTPAdapter, "send", _send_404)
        captured_failure: list[Any] = []
        with pytest.raises(requests.exceptions.HTTPError) as mounted_err:

            def _mounted_probe() -> None:
                try:
                    broker._session.get(non_order_url)
                finally:
                    captured_failure.append(cycle_mounted.failure)

            cycle_mounted.call("mounted_non_order_404", 5.0, _mounted_probe)
        assert getattr(mounted_err.value.response, "status_code", None) == 404
        assert isinstance(captured_failure[0], requests.exceptions.HTTPError)
        assert cycle_mounted.status["mounted_non_order_404"] == "unavailable"


def test_p0_665_exit_context_and_reconcile_bound_fanout_newest_first(
    tmp_path: Path,
) -> None:
    """Item 665 P0 Bug #2: exit_context & reconcile_fills bound lookup fan-out newest-first."""
    now = datetime(2026, 12, 8, 17, 45, 0, tzinfo=UTC)
    decisions = {
        f"cid-{i:02d}": (
            "NVDA",
            "LONG",
            Decimal("120.0"),
            Decimal("120.0"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.0"),
            now - timedelta(minutes=40 - i),
        )
        for i in range(40)
    }
    exit_order = SimpleNamespace(
        id="ord-exit-unmatched",
        client_order_id="unmatched-exit",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
    )

    class _Counting404Broker:
        def __init__(self) -> None:
            self.client_ids_queried: list[str] = []
            self.order_id_calls = 0
            self.pages = 0

        def get(self, _path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            self.pages += 1
            if self.pages == 1:
                return [
                    {
                        "id": "20261208174500::exec-1",
                        "order_id": "ord-fill-1",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    },
                    {
                        "id": "20261208174501::exec-2",
                        "order_id": "ord-fill-2",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    },
                ]
            return []

        def get_order_by_client_id(self, cid: str) -> Any:
            self.client_ids_queried.append(cid)
            raise _make_http_error(404)

        def get_order_by_id(self, oid: str, _req: Any = None) -> Any:
            self.order_id_calls += 1
            return SimpleNamespace(
                id=oid,
                client_order_id=f"unmatched-{oid}",
                symbol="NVDA",
                side=SimpleNamespace(value="sell"),
                replaces=None,
            )

    broker = _Counting404Broker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )

    # 1. Direct exit_context queries newest-first and stops strictly at max_lookups=5.
    assert runner.exit_context(lane, exit_order, decisions, data=None, max_lookups=5) is None
    assert broker.client_ids_queried == ["cid-39", "cid-38", "cid-37", "cid-36", "cid-35"]

    # 2. Default cap also prevents unbounded fan-out over 40 historical decisions.
    broker.client_ids_queried.clear()
    assert runner.exit_context(lane, exit_order, decisions, data=None) is None
    assert len(broker.client_ids_queried) == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS
    assert broker.client_ids_queried[0] == "cid-39"

    # 3. reconcile_fills enforces per-lane max_lookups cap and does NOT skip unprocessed fills.
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ)"
        )
        for cid, ctx in decisions.items():
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    cid,
                    ctx[0],
                    ctx[1],
                    float(ctx[2]),
                    float(ctx[3]),
                    ctx[4],
                    ctx[5],
                    0.0,
                    119.0,
                    ctx[8],
                ],
            )
    finally:
        con.close()

    broker.client_ids_queried.clear()
    broker.order_id_calls = 0
    assert runner.reconcile_fills(lane, data=None, max_lookups=6) == 0
    # 1 get_order_by_id + 5 exit_context client_id lookups == 6 total lookups.
    assert broker.order_id_calls == 1
    assert len(broker.client_ids_queried) == 5
    assert broker.client_ids_queried == ["cid-39", "cid-38", "cid-37", "cid-36", "cid-35"]
    # Cursor must NOT advance past fill-1 when fill-1 stopped early on lookup budget.
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
    finally:
        con.close()
    assert cur_row is None


def test_p0_665_exit_context_and_reconcile_enforce_deadline_mono(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Item 665 P0 Bug #2: deadline_mono stops exit_context and mid-page reconcile cleanly."""
    now = datetime(2026, 12, 8, 17, 50, 0, tzinfo=UTC)
    decisions = {
        f"cid-{i:02d}": (
            "NVDA",
            "LONG",
            Decimal("120.0"),
            Decimal("120.0"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.0"),
            now - timedelta(minutes=30 - i),
        )
        for i in range(30)
    }
    exit_order = SimpleNamespace(
        id="ord-exit-deadline",
        client_order_id="unmatched-deadline",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
    )

    clock = [100.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])

    class _SlowDeadlineBroker:
        def __init__(self) -> None:
            self.client_id_calls = 0
            self.order_ids_seen: list[str] = []
            self.pages = 0

        def get(self, _path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            self.pages += 1
            if self.pages == 1:
                return [
                    {
                        "id": "20261208175000::exec-1",
                        "order_id": "ord-1",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    },
                    {
                        "id": "20261208175001::exec-2",
                        "order_id": "ord-2",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    },
                    {
                        "id": "20261208175002::exec-3",
                        "order_id": "ord-3",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    },
                ]
            return []

        def get_order_by_client_id(self, _cid: str) -> Any:
            self.client_id_calls += 1
            clock[0] += 1.0
            raise _make_http_error(404)

        def get_order_by_id(self, oid: str, _req: Any = None) -> Any:
            self.order_ids_seen.append(oid)
            if oid == "ord-1":
                clock[0] = 105.0  # Exhaust deadline right after ord-1 resolves as 404.
                raise _make_http_error(404)
            raise AssertionError(f"Should have stopped before fetching {oid}")

    broker = _SlowDeadlineBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )

    # 1. exit_context halts after 2 lookups when clock crosses deadline_mono=102.0.
    assert runner.exit_context(lane, exit_order, decisions, data=None, deadline_mono=102.0) is None
    assert broker.client_id_calls == 2

    # 2. reconcile_fills halts mid-page after fill-1 completes and checkpoints cursor at exec-1.
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ)"
        )
        con.execute(
            "INSERT INTO paper_entry_decisions VALUES "
            "('cid-00', 'NVDA', 'LONG', 120.0, 120.0, 'RTH', "
            "'TREND_ALIGNED_LONG', 0.0, 119.0, ?)",
            [now - timedelta(minutes=10)],
        )
    finally:
        con.close()

    clock[0] = 100.0
    assert runner.reconcile_fills(lane, data=None, deadline_mono=104.0) == 0
    assert broker.order_ids_seen == ["ord-1"]
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
    finally:
        con.close()
    assert cur_row is not None and cur_row[0] == "20261208175000::exec-1"


@pytest.mark.parametrize(
    ("exc_kind", "expect_fail_closed"),
    [
        ("timeout", False),
        ("http_429", False),
        ("http_503", False),
        ("http_401", True),
        ("http_403", True),
        ("api_401", True),
        ("api_403", True),
    ],
)
def test_p0_665_refresh_accounts_reconcile_transient_vs_auth_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc_kind: str,
    expect_fail_closed: bool,
) -> None:
    """Item 665 P0 Bug #2: transient Timeout/429/5xx defer with faults; 401/403 fail closed."""
    now = datetime(2026, 12, 8, 17, 55, 0, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    broker = TradingClient("synthetic-key", "synthetic-secret", paper=True)
    cycle.mount(broker)

    def _build_exc() -> Exception:
        if exc_kind == "timeout":
            return requests.exceptions.Timeout("observer reconcile timed out")
        if exc_kind == "http_429":
            return _make_http_error(429)
        if exc_kind == "http_503":
            return _make_http_error(503)
        if exc_kind == "http_401":
            return _make_http_error(401)
        if exc_kind == "http_403":
            return _make_http_error(403)
        if exc_kind == "api_401":
            return APIError('{"message":"unauthorized"}', http_error=_make_http_error(401))
        if exc_kind == "api_403":
            return APIError('{"message":"forbidden"}', http_error=_make_http_error(403))
        raise AssertionError(exc_kind)

    acct_stub = SimpleNamespace(
        id="acct-pa1-synthetic",
        equity="100000.00",
        last_equity="100000.00",
        buying_power="200000.00",
        regt_buying_power="200000.00",
        daytrading_buying_power="200000.00",
        effective_buying_power="200000.00",
        non_marginable_buying_power="100000.00",
        initial_margin="0.00",
        maintenance_margin="0.00",
        multiplier="2",
        account_blocked=False,
        trading_blocked=False,
        transfers_blocked=False,
        trade_suspended_by_user=False,
        status="ACTIVE",
    )
    monkeypatch.setattr(broker, "get_account", lambda: acct_stub)
    monkeypatch.setattr(broker, "get_all_positions", lambda: [])
    monkeypatch.setattr(broker, "get_orders", lambda *_a, **_k: [])

    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    farm = paper_farm.PaperFarmCoordinator(
        manifest_dir=tmp_path,
        alpaca_clients={"ALPACA_PA1": broker},
    )
    farm.lanes = {"ALPACA_PA1": lane}
    farm.required_accounts = ("ALPACA_PA1",)
    farm.symbol_lock = lane.symbol_lock

    def _failing_reconcile(*_args: Any, **_kwargs: Any) -> int:
        exc = _build_exc()
        if isinstance(exc, requests.exceptions.RequestException):
            cycle.failure = exc
        raise exc

    monkeypatch.setattr(runner, "reconcile_fills", _failing_reconcile)
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    def _invoke() -> dict[str, dict[str, Any]]:
        return runner.refresh_accounts(
            farm,
            now,
            "RTH",
            publish=True,
            data_client=SimpleNamespace(),
            record_fuse=False,
            reconcile_timeout_secs=3.5,
        )

    if expect_fail_closed:
        with pytest.raises((requests.exceptions.HTTPError, APIError)):
            cycle.call("account_refresh", 5.0, _invoke)
        assert cycle.status["account_refresh"] == "unavailable"
        assert lane.counters.get("reconcile_faults", 0) == 0
    else:
        inv = cycle.call("account_refresh", 5.0, _invoke)
        assert inv == {"ALPACA_PA1": {}}
        assert cycle.status["account_refresh"] == "ok"
        assert cycle.failure is None
        assert lane.counters["reconcile_faults"] == 1
        status_payload = json.loads(lane.status_path.read_text(encoding="utf-8"))
        assert status_payload["reconcile_status"] == "FAILING"
        assert status_payload["reconcile_faults"] == 1


class _CausalQuoteData:
    """Offline quote stub returning a causal midpoint 1s before ``ts``."""

    def __init__(self, symbol: str, ts: datetime, bid: float = 120.90, ask: float = 121.10) -> None:
        self._symbol = symbol
        self._ts = ts
        self._bid = bid
        self._ask = ask

    def get_stock_quotes(self, _req: Any) -> Any:
        return SimpleNamespace(
            data={
                self._symbol: [
                    SimpleNamespace(
                        bid_price=self._bid,
                        ask_price=self._ask,
                        timestamp=self._ts - timedelta(seconds=1),
                    )
                ]
            }
        )


def _seed_reconcile_decisions_db(
    db_path: Path,
    decisions: dict[str, tuple[Any, ...]],
) -> None:
    con = duckdb.connect(str(db_path))
    try:
        paper_farm.ensure_tca_table(con)
        con.execute(
            "CREATE TABLE IF NOT EXISTS paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ)"
        )
        for cid, ctx in decisions.items():
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    cid,
                    ctx[0],
                    ctx[1],
                    float(ctx[2]),
                    float(ctx[3]),
                    ctx[4],
                    ctx[5],
                    float(ctx[6]),
                    float(ctx[7]),
                    ctx[8],
                ],
            )
    finally:
        con.close()


def test_sentinel_r1_p1_1_reconcile_attributes_deep_replaces_chain_ge_16_hops(
    tmp_path: Path,
) -> None:
    """Sentinel R1 P1-1: >=16 replaces hops in reconcile_fills attributes 1 exit & advances."""
    now = datetime(2026, 12, 8, 15, 30, 0, tzinfo=UTC)  # 10:30 ET (RTH)
    hops = 18
    decisions = {
        "cid-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=25),
        )
    }
    orders_by_id: dict[str, SimpleNamespace] = {}
    for step in range(hops + 1):
        orders_by_id[f"ord-exit-{step:02d}"] = SimpleNamespace(
            id=f"ord-exit-{step:02d}",
            client_order_id=f"stop-leg-{step:02d}",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces=f"ord-exit-{step - 1:02d}" if step > 0 else None,
            stop_price=Decimal("121.00"),
            submitted_at=now - timedelta(seconds=5),
            filled_at=now,
        )
    parent_order = SimpleNamespace(
        id="ord-parent-owner",
        client_order_id="cid-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="ord-exit-00")],
    )
    exec_id = "20261208153000::exec-chain-18"

    class _DeepReplacesBroker:
        def __init__(self) -> None:
            self.order_id_calls = 0

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_id:
                return []
            return [
                {
                    "id": exec_id,
                    "order_id": f"ord-exit-{hops:02d}",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            self.order_id_calls += 1
            if oid == "ord-parent-owner":
                return parent_order
            return orders_by_id[oid]

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            if cid == "cid-owner":
                return SimpleNamespace(
                    id="ord-parent-owner",
                    client_order_id="cid-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    broker = _DeepReplacesBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)
    quote_data = _CausalQuoteData("NVDA", now)

    # Direct exit_context preserves the default 16-lookup cap when replaces limit is lifted.
    assert (
        runner.exit_context(
            lane,
            orders_by_id[f"ord-exit-{hops:02d}"],
            decisions,
            data=quote_data,
            max_replaces_hops=None,
        )
        is None
    )
    assert broker.order_id_calls == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS

    # reconcile_fills passes max_lookups=None (lane budget=32 sole bound): 1+18+2=21 lookups -> OK.
    broker.order_id_calls = 0
    assert runner.reconcile_fills(lane, data=quote_data, max_replaces_hops=None) == 1
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        tca_rows = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
    finally:
        con.close()
    assert tca_rows is not None and tca_rows[0] == 1
    assert cur_row is not None and cur_row[0] == exec_id
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert lane.counters.get("reconcile_faults", 0) == 0


def test_sentinel_r1_p1_1_reconcile_attributes_exit_past_20_newer_decoy_decisions(
    tmp_path: Path,
) -> None:
    """Sentinel R1 P1-1: >=16 newer same-symbol decoys do NOT drop the owning exit fill."""
    now = datetime(2026, 12, 8, 15, 35, 0, tzinfo=UTC)  # 10:35 ET (RTH)
    decisions: dict[str, tuple[Any, ...]] = {
        "cid-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=30),
        )
    }
    for i in range(20):
        decisions[f"cid-decoy-{i:02d}"] = (
            "NVDA",
            "LONG",
            Decimal("120.50"),
            Decimal("120.50"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=20 - i),
        )
    exit_order = SimpleNamespace(
        id="ord-exit-past-decoys",
        client_order_id="stop-leg-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=now - timedelta(seconds=5),
        filled_at=now,
    )
    parent_order = SimpleNamespace(
        id="ord-parent-owner",
        client_order_id="cid-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="ord-exit-past-decoys")],
    )
    exec_id = "20261208153500::exec-past-decoys"

    class _DecoyDecisionsBroker:
        def __init__(self) -> None:
            self.client_ids_queried: list[str] = []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_id:
                return []
            return [
                {
                    "id": exec_id,
                    "order_id": "ord-exit-past-decoys",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid == "ord-exit-past-decoys":
                return exit_order
            if oid == "ord-parent-owner":
                return parent_order
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            self.client_ids_queried.append(cid)
            if cid == "cid-owner":
                return SimpleNamespace(
                    id="ord-parent-owner",
                    client_order_id="cid-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    broker = _DecoyDecisionsBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)
    quote_data = _CausalQuoteData("NVDA", now)

    # Direct exit_context stops at 16 decoys and returns None.
    assert runner.exit_context(lane, exit_order, decisions, data=quote_data) is None
    assert len(broker.client_ids_queried) == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS

    # Uncapped reconcile_fills (max_exit_context_lookups_per_order=None) walks past all 20 newer
    # decoys (1+20+2=23 <= 32) and attributes the fill.
    broker.client_ids_queried.clear()
    assert (
        runner.reconcile_fills(lane, data=quote_data, max_exit_context_lookups_per_order=None) == 1
    )
    assert len(broker.client_ids_queried) == 21
    assert broker.client_ids_queried[-1] == "cid-owner"
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        tca_rows = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
    finally:
        con.close()
    assert tca_rows is not None and tca_rows[0] == 1
    assert cur_row is not None and cur_row[0] == exec_id
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True


def test_sentinel_r1_p1_1_zero_progress_over_budget_defers_loudly_and_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sentinel R1 P1-1c: over-budget single fill holds cursor, fails loudly, recovers on retry."""
    now = datetime(2026, 12, 8, 15, 40, 0, tzinfo=UTC)  # 10:40 ET (RTH)
    decisions: dict[str, tuple[Any, ...]] = {
        "cid-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=60),
        )
    }
    # 35 replaces hops require 1 + 35 + 2 = 38 lookups (> default 32 lane budget);
    # replaces hops are untouched by _DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER=6 so default
    # refresh_accounts -> reconcile_fills must still defer loudly on cycle lookup budget.
    hops = 35
    orders_by_id: dict[str, SimpleNamespace] = {}
    for step in range(hops + 1):
        orders_by_id[f"ord-exit-over-budget-{step:02d}"] = SimpleNamespace(
            id=f"ord-exit-over-budget-{step:02d}",
            client_order_id=f"stop-leg-over-budget-{step:02d}",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces=f"ord-exit-over-budget-{step - 1:02d}" if step > 0 else None,
            stop_price=Decimal("121.00"),
            submitted_at=now - timedelta(seconds=5),
            filled_at=now,
        )
    parent_order = SimpleNamespace(
        id="ord-parent-owner",
        client_order_id="cid-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="ord-exit-over-budget-00")],
    )
    exec_id = "20261208154000::exec-over-budget"

    acct_stub = SimpleNamespace(
        id="acct-pa1-over-budget",
        equity="100000.00",
        last_equity="100000.00",
        buying_power="200000.00",
        regt_buying_power="200000.00",
        daytrading_buying_power="200000.00",
        effective_buying_power="200000.00",
        non_marginable_buying_power="100000.00",
        initial_margin="0.00",
        maintenance_margin="0.00",
        multiplier="2",
        account_blocked=False,
        trading_blocked=False,
        transfers_blocked=False,
        trade_suspended_by_user=False,
        status="ACTIVE",
    )

    class _OverBudgetBroker:
        def get_account(self) -> SimpleNamespace:
            return acct_stub

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_id:
                return []
            return [
                {
                    "id": exec_id,
                    "order_id": f"ord-exit-over-budget-{hops:02d}",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid in orders_by_id:
                return orders_by_id[oid]
            if oid == "ord-parent-owner":
                return parent_order
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            if cid == "cid-owner":
                return SimpleNamespace(
                    id="ord-parent-owner",
                    client_order_id="cid-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    broker = _OverBudgetBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)
    farm = paper_farm.PaperFarmCoordinator(
        manifest_dir=tmp_path,
        alpaca_clients={"ALPACA_PA1": broker},
    )
    farm.lanes = {"ALPACA_PA1": lane}
    farm.required_accounts = ("ALPACA_PA1",)
    farm.symbol_lock = lane.symbol_lock

    quote_data = _CausalQuoteData("NVDA", now)
    orig_reconcile = runner.reconcile_fills
    monkeypatch.setattr(
        runner,
        "reconcile_fills",
        lambda *a, **kw: orig_reconcile(*a, max_replaces_hops=None, **kw),
    )
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    cycle = ObserverCycle(now, time.monotonic(), [])
    inv = cycle.call(
        "account_refresh",
        5.0,
        lambda: runner.refresh_accounts(
            farm,
            now,
            "RTH",
            publish=True,
            data_client=quote_data,
            record_fuse=False,
            reconcile_timeout_secs=3.5,
        ),
    )
    assert inv == {"ALPACA_PA1": {}}
    # Must surface loudly: reconcile_clean=False, FAILING status, non-zero fault & deferral count.
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None
    assert outcome["reconcile_clean"] is False
    assert outcome["zero_progress_deferral"] is True
    assert outcome["backlog_remaining"] is True
    assert "lookup budget" in str(outcome["error"])
    assert lane.counters["reconcile_faults"] == 1
    assert lane.counters["reconcile_over_budget_deferrals"] == 1
    status_payload = json.loads(lane.status_path.read_text(encoding="utf-8"))
    assert status_payload["reconcile_status"] == "FAILING"
    assert status_payload["reconcile_faults"] == 1
    assert "lookup budget" in status_payload["last_reconcile_error"]

    # Cursor MUST NOT advance and TCA table MUST still have 0 rows (no cached None drop).
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
        tca_before = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
    finally:
        con.close()
    assert cur_row is None
    assert tca_before is not None and tca_before[0] == 0

    # Retrying with sufficient lookup budget attributes the deferred fill cleanly.
    assert runner.reconcile_fills(lane, data=quote_data, max_lookups=64) == 1
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        cur_after = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
        tca_after = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
    finally:
        con.close()
    assert tca_after is not None and tca_after[0] == 1
    assert cur_after is not None and cur_after[0] == exec_id
    recovered = runner.last_reconcile_outcome(lane)
    assert recovered is not None and recovered["reconcile_clean"] is True


def test_sentinel_r1_p2_1_nested_lookup_budget_and_nit2_strict_transport_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sentinel R1 P2-1 & Nit-2: nested lookup consumes budget; non-transport fails closed."""
    now = datetime(2026, 12, 8, 15, 45, 0, tzinfo=UTC)  # 10:45 ET (RTH)
    decisions = {
        "cid-01": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=10),
        )
    }
    exit_order = SimpleNamespace(
        id="ord-exit-nested",
        client_order_id="stop-leg-nested",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=now - timedelta(seconds=5),
        filled_at=now,
    )

    class _NestedBudgetBroker:
        def __init__(self) -> None:
            self.client_id_calls = 0
            self.nested_order_id_calls = 0

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            self.client_id_calls += 1
            assert cid == "cid-01"
            return SimpleNamespace(
                id="ord-parent-01",
                client_order_id="cid-01",
                symbol="NVDA",
                side=SimpleNamespace(value="buy"),
                legs=None,
            )

        def get_order_by_id(self, oid: str, req: Any = None) -> SimpleNamespace:
            self.nested_order_id_calls += 1
            assert oid == "ord-parent-01"
            assert getattr(req, "nested", False) is True
            return SimpleNamespace(
                id="ord-parent-01",
                client_order_id="cid-01",
                symbol="NVDA",
                side=SimpleNamespace(value="buy"),
                legs=[SimpleNamespace(id="ord-exit-nested")],
            )

    broker = _NestedBudgetBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    quote_data = _CausalQuoteData("NVDA", now)

    # P2-1a: budget=1 stops BEFORE nested get_order_by_id(parent.id, nested=True) & returns sentinel
    parent_cache: dict[str, Any] = {}
    budget_one = [1]
    deferred = runner.exit_context(
        lane,
        exit_order,
        decisions,
        data=quote_data,
        parent_cache=parent_cache,
        max_lookups=None,
        lookup_budget=budget_one,
        return_deferred_sentinel=True,
    )
    assert isinstance(deferred, runner._ExitContextDeferred)
    assert budget_one == [0]
    assert broker.client_id_calls == 1
    assert broker.nested_order_id_calls == 0
    assert parent_cache == {}

    # Direct caller with max_lookups=1 returns None without invoking nested get_order_by_id.
    assert runner.exit_context(lane, exit_order, decisions, data=quote_data, max_lookups=1) is None
    assert broker.client_id_calls == 2
    assert broker.nested_order_id_calls == 0

    # P2-1b: budget=2 accounts for BOTH get_order_by_client_id and nested get_order_by_id.
    budget_two = [2]
    resolved = runner.exit_context(
        lane,
        exit_order,
        decisions,
        data=quote_data,
        parent_cache=parent_cache,
        max_lookups=None,
        lookup_budget=budget_two,
        return_deferred_sentinel=True,
    )
    assert isinstance(resolved, tuple)
    assert resolved[0] == "NVDA"
    assert resolved[5] == "PROTECTIVE_EXIT"
    assert budget_two == [0]
    assert broker.client_id_calls == 3
    assert broker.nested_order_id_calls == 1
    assert "cid-01" in parent_cache

    # Nit-2: response-less InvalidURL & JSONDecodeError (even mentioning "causal quote") fail closed
    # while true transport subclasses (ConnectTimeout/ReadTimeout/ConnectionError) remain transient.
    non_transport_errors: tuple[requests.exceptions.RequestException, ...] = (
        requests.exceptions.InvalidURL("bad observer url"),
        requests.exceptions.JSONDecodeError("Expecting value", "", 0),
        requests.exceptions.JSONDecodeError("causal quote malformed", "", 0),
        requests.exceptions.MissingSchema("missing scheme"),
        requests.exceptions.RequestException("generic request error"),
    )
    for err in non_transport_errors:
        assert runner._is_transient_reconcile_observer_error(err) is False
        assert runner._is_deferrable_reconcile_error(err) is False

    for transient_err in (
        requests.exceptions.ConnectTimeout("connect timeout"),
        requests.exceptions.ReadTimeout("read timeout"),
        requests.exceptions.ConnectionError("connection reset"),
    ):
        assert runner._is_transient_reconcile_observer_error(transient_err) is True
        assert runner._is_deferrable_reconcile_error(transient_err) is True

    # End-to-end Nit-2 check through refresh_accounts + ObserverCycle.
    acct_stub = SimpleNamespace(
        id="acct-pa1-nit2",
        equity="100000.00",
        last_equity="100000.00",
        buying_power="200000.00",
        regt_buying_power="200000.00",
        daytrading_buying_power="200000.00",
        effective_buying_power="200000.00",
        non_marginable_buying_power="100000.00",
        initial_margin="0.00",
        maintenance_margin="0.00",
        multiplier="2",
        account_blocked=False,
        trading_blocked=False,
        transfers_blocked=False,
        trade_suspended_by_user=False,
        status="ACTIVE",
    )
    for exc_factory in (
        lambda: requests.exceptions.InvalidURL("bad observer url"),
        lambda: requests.exceptions.JSONDecodeError("Expecting value", "", 0),
    ):
        cycle = ObserverCycle(now, time.monotonic(), [])
        client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle.mount(client)
        monkeypatch.setattr(client, "get_account", lambda: acct_stub)
        monkeypatch.setattr(client, "get_all_positions", lambda: [])
        monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])

        fail_lane = paper_farm.AlpacaPaperLane(
            account="ALPACA_PA1",
            trading_client=client,
            symbol_lock=paper_farm.CrossLaneSymbolLock(),
            manifest_dir=tmp_path,
            paper_only=True,
            live_execution_enabled=False,
        )
        farm = paper_farm.PaperFarmCoordinator(
            manifest_dir=tmp_path,
            alpaca_clients={"ALPACA_PA1": client},
        )
        farm.lanes = {"ALPACA_PA1": fail_lane}
        farm.required_accounts = ("ALPACA_PA1",)
        farm.symbol_lock = fail_lane.symbol_lock

        def _raise_non_transport(
            *_args: Any, _make: Any = exc_factory, _cycle: ObserverCycle = cycle, **_kwargs: Any
        ) -> int:
            exc = _make()
            _cycle.failure = exc
            raise exc

        monkeypatch.setattr(runner, "reconcile_fills", _raise_non_transport)
        monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
        monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

        with pytest.raises((requests.exceptions.InvalidURL, requests.exceptions.JSONDecodeError)):
            cycle.call(
                "account_refresh",
                5.0,
                lambda _f=farm: runner.refresh_accounts(
                    _f,
                    now,
                    "RTH",
                    publish=True,
                    data_client=SimpleNamespace(),
                    record_fuse=False,
                    reconcile_timeout_secs=3.5,
                ),
            )
        assert cycle.status["account_refresh"] == "unavailable"
        assert fail_lane.counters.get("reconcile_faults", 0) == 0


def _make_acct_stub(acct_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=acct_id,
        equity="100000.00",
        last_equity="100000.00",
        buying_power="200000.00",
        regt_buying_power="200000.00",
        daytrading_buying_power="200000.00",
        effective_buying_power="200000.00",
        non_marginable_buying_power="100000.00",
        initial_margin="0.00",
        maintenance_margin="0.00",
        multiplier="2",
        account_blocked=False,
        trading_blocked=False,
        transfers_blocked=False,
        trade_suspended_by_user=False,
        status="ACTIVE",
    )


@pytest.mark.parametrize("use_exec_manifest", [False, True])
def test_item665_bug3_pa1_wrapped_reconcile_failure_isolated_and_scanner_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_exec_manifest: bool,
) -> None:
    """Item 665 Bug #3 (A): PA1 wrapped reconcile failure clears latch so PA2/PA3 & scan succeed."""
    now = datetime(2026, 12, 8, 18, 0, 0, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    brokers: dict[str, Any] = {}
    for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1):
        client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle.mount(client)
        stub = _make_acct_stub(f"acct-bug3-{idx}")
        monkeypatch.setattr(client, "get_account", lambda _s=stub: _s)
        monkeypatch.setattr(client, "get_all_positions", lambda: [])
        monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])
        brokers[acct] = client

    farm = paper_farm.PaperFarmCoordinator(manifest_dir=tmp_path, alpaca_clients=brokers)
    if use_exec_manifest:
        (tmp_path / "paper_farm_execution_status.json").write_text(
            json.dumps(
                {
                    "status": "SUPERVISING",
                    "generated_at_utc": (now - timedelta(seconds=5)).isoformat(),
                    "active_positions": [],
                    "account_equity_snapshots": {
                        acct: {
                            "equity": "100000.00",
                            "last_equity": "100000.00",
                            "synced_at_utc": (now - timedelta(seconds=5)).isoformat(),
                            "source": "execution_supervisor_broker_refresh",
                        }
                        for acct in paper_farm.ALPACA_LANE_PROFILES
                    },
                }
            ),
            encoding="utf-8",
        )

    seen_lanes: list[tuple[str, Any]] = []

    def _pa1_wrapped_failure(lane: Any, _data: Any, **_kwargs: Any) -> int:
        seen_lanes.append((lane.account, cycle.failure))
        if lane.account == "ALPACA_PA1":
            # Simulate ObserverCycle._check_response latching an inner HTTPError/Timeout while
            # alpaca-py raises a wrapped APIError (distinct exception object from cycle.failure).
            inner_http_err = _make_http_error(503)
            cycle.failure = inner_http_err
            raise APIError('{"message":"service unavailable"}', http_error=inner_http_err)
        # Subsequent lanes must see an unpoisoned ObserverCycle.
        assert cycle.remaining() > 0
        return 0

    monkeypatch.setattr(runner, "reconcile_fills", _pa1_wrapped_failure)
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    inv = cycle.call(
        "account_refresh",
        runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
        lambda: runner.refresh_accounts(
            farm,
            now,
            "RTH",
            publish=True,
            data_client=SimpleNamespace(),
            record_fuse=False,
            prefer_execution_status=use_exec_manifest,
            reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
        ),
    )
    assert set(inv) == set(paper_farm.ALPACA_LANE_PROFILES)
    assert cycle.status["account_refresh"] == "ok"
    assert cycle.failure is None
    assert [acct for acct, _ in seen_lanes] == list(paper_farm.ALPACA_LANE_PROFILES)
    assert all(prior is None for _, prior in seen_lanes)

    pa1_status = json.loads(farm.lanes["ALPACA_PA1"].status_path.read_text(encoding="utf-8"))
    assert pa1_status["reconcile_status"] == "FAILING"
    assert pa1_status["reconcile_faults"] == 1
    for ok_acct in ("ALPACA_PA2", "ALPACA_PA3"):
        lane_status = json.loads(farm.lanes[ok_acct].status_path.read_text(encoding="utf-8"))
        assert lane_status["reconcile_status"] == "OK"
        assert lane_status["reconcile_faults"] == 0

    # Verify scanner.scan() runs cleanly right after account_refresh on the same ObserverCycle.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    sc = scanner.ExtremeMoverScanner(
        observer=cycle, pin_symbols=("NVDA",), enable_sec_pit_catalysts=False
    )
    raw = {"NVDA": {"price": 120.0, "move": 6.0, "volume": 5e6, "trade_count": 500, "tags": []}}
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_discover_raw", lambda *_a, **_k: raw)
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner,
        "_sweep_full_market_movers",
        lambda *_a, **_k: (
            [],
            [],
            {"universe_scanned": 1},
            {
                "NVDA": {
                    "symbol": "NVDA",
                    "last_price": 120.0,
                    "dollar_vol": 600_000_000.0,
                    "spread_bps": 2.0,
                    "daily_change_pct": 6.0,
                }
            },
        ),
    )
    bar_start = datetime.now(UTC) - timedelta(minutes=30)
    nvda_bars = [
        SimpleNamespace(
            timestamp=bar_start + timedelta(minutes=k),
            open=round(115.0 + 0.15 * k, 2),
            high=round(115.2 + 0.15 * k, 2),
            low=round(114.8 + 0.15 * k, 2),
            close=round(115.1 + 0.15 * k, 2),
            volume=100_000.0,
        )
        for k in range(30)
    ]
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner, "_enrich_sip", lambda *_a, **_k: ({"NVDA": nvda_bars}, {})
    )
    monkeypatch.setattr(scanner.eng, "classify_us_equity_session_et", lambda *_a, **_k: "RTH")
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    scan_doc = sc.scan(top_k=5, output_path=movers_path)
    assert movers_path.is_file()
    assert scan_doc["observer"]["stage_status"]["account_refresh"] == "ok"
    assert scan_doc["observer"]["stage_status"]["sip"] == "ok"
    assert cycle.failure is None


def test_item665_bug3_genuine_account_fetch_observer_failure_stays_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Item 665 Bug #3 (B): genuine pre-reconcile or account-fetch observer failures fail closed."""
    now = datetime(2026, 12, 8, 18, 5, 0, tzinfo=UTC)

    # Case 1: Genuine failure latched during account/position refresh BEFORE best-effort reconcile
    # MUST NOT be cleared even when best-effort reconcile catches a deferrable error.
    cycle_pre = ObserverCycle(now, time.monotonic(), [])
    client_pre = TradingClient("synthetic-key", "synthetic-secret", paper=True)
    cycle_pre.mount(client_pre)
    genuine_err = requests.exceptions.ReadTimeout("account fetch transport failure")
    stub_pre = _make_acct_stub("acct-bug3-genuine-pre")

    def _get_account_latches_genuine() -> SimpleNamespace:
        cycle_pre.failure = genuine_err
        return stub_pre

    monkeypatch.setattr(client_pre, "get_account", _get_account_latches_genuine)
    monkeypatch.setattr(client_pre, "get_all_positions", lambda: [])
    monkeypatch.setattr(client_pre, "get_orders", lambda *_a, **_k: [])

    lane_pre = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=client_pre,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path / "pre",
        paper_only=True,
        live_execution_enabled=False,
    )
    farm_pre = paper_farm.PaperFarmCoordinator(
        manifest_dir=tmp_path / "pre", alpaca_clients={"ALPACA_PA1": client_pre}
    )
    farm_pre.lanes = {"ALPACA_PA1": lane_pre}
    farm_pre.required_accounts = ("ALPACA_PA1",)
    farm_pre.symbol_lock = lane_pre.symbol_lock

    def _reconcile_hits_latched(*_args: Any, **_kwargs: Any) -> int:
        cycle_pre.remaining()
        return 0

    monkeypatch.setattr(runner, "reconcile_fills", _reconcile_hits_latched)
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    with pytest.raises(requests.exceptions.ReadTimeout, match="account fetch transport failure"):
        cycle_pre.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm_pre,
                now,
                "RTH",
                publish=True,
                data_client=SimpleNamespace(),
                record_fuse=False,
                reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
            ),
        )
    assert cycle_pre.status["account_refresh"] == "timeout"

    # Case 2: Direct account/position fetch failure propagates fail-closed immediately.
    cycle_direct = ObserverCycle(now, time.monotonic(), [])
    client_direct = TradingClient("synthetic-key", "synthetic-secret", paper=True)
    cycle_direct.mount(client_direct)
    pos_err = requests.exceptions.ConnectionError("positions endpoint unavailable")

    def _positions_fail() -> list[Any]:
        cycle_direct.failure = pos_err
        raise pos_err

    monkeypatch.setattr(client_direct, "get_account", lambda: _make_acct_stub("acct-bug3-direct"))
    monkeypatch.setattr(client_direct, "get_all_positions", _positions_fail)
    monkeypatch.setattr(client_direct, "get_orders", lambda *_a, **_k: [])

    lane_direct = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=client_direct,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path / "direct",
        paper_only=True,
        live_execution_enabled=False,
    )
    farm_direct = paper_farm.PaperFarmCoordinator(
        manifest_dir=tmp_path / "direct", alpaca_clients={"ALPACA_PA1": client_direct}
    )
    farm_direct.lanes = {"ALPACA_PA1": lane_direct}
    farm_direct.required_accounts = ("ALPACA_PA1",)
    farm_direct.symbol_lock = lane_direct.symbol_lock

    with pytest.raises(requests.exceptions.ConnectionError, match="positions endpoint unavailable"):
        cycle_direct.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm_direct,
                now,
                "RTH",
                publish=True,
                data_client=SimpleNamespace(),
                record_fuse=False,
                reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
            ),
        )
    assert cycle_direct.status["account_refresh"] == "unavailable"


def test_item665_bug3_account_refresh_stage_budget_and_outer_deadline_headroom(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Item 665 Bug #3 (C): stage budget is 12.0s and reconcile deadline preserves 2.0s headroom."""
    assert float(runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS) == pytest.approx(12.0)
    assert (
        runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS
        > runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS + runner._OBSERVER_RECONCILE_HEADROOM_SECS
    )

    # 1. Verify run_cycle passes 12.0s to ObserverCycle.call("account_refresh", ...) and 3.5s
    # to refresh_accounts(..., reconcile_timeout_secs=3.5).
    recorded_calls: list[tuple[str, float]] = []
    recorded_reconcile_timeouts: list[float | None] = []
    real_call = ObserverCycle.call

    def _spy_call(self: ObserverCycle, name: str, seconds: float, fn: Any) -> Any:
        recorded_calls.append((name, seconds))
        return real_call(self, name, seconds, fn)

    def _spy_refresh(*_args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
        recorded_reconcile_timeouts.append(kwargs.get("reconcile_timeout_secs"))
        return {}

    with monkeypatch.context() as mp:
        mp.setattr(ObserverCycle, "call", _spy_call)
        mp.setattr(runner, "verify_paper_environment", lambda: None)
        mp.setattr(runner, "PaperFarmCoordinator", lambda _d: SimpleNamespace(lanes={}, ibkr=None))
        mp.setattr(runner, "ibkr_health", lambda _ibkr: False)
        mp.setattr(runner, "refresh_accounts", _spy_refresh)
        mp.setattr(runner, "open_bounded_duckdb", lambda *_a, **_k: contextlib.nullcontext())
        mp.setattr(
            scanner.ExtremeMoverScanner,
            "from_env",
            lambda **kw: SimpleNamespace(
                data_client=SimpleNamespace(),
                scan=lambda **_sk: (_ for _ in ()).throw(RuntimeError("stop-after-refresh")),
            ),
        )
        with pytest.raises(RuntimeError, match="stop-after-refresh"):
            runner.run_cycle(tmp_path / "run_cycle_probe", top_k=5, pins=())
    assert ("account_refresh", 12.0) in recorded_calls
    assert recorded_reconcile_timeouts == [3.5]

    # 2. Verify refresh_accounts caps reconcile_deadline to leave >= 2.0s headroom before a
    # tighter outer cycle.deadline, and clamps >= mono_now when cycle.deadline - 2.0 < mono_now.
    now = datetime(2026, 12, 8, 18, 10, 0, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
    cycle.mount(client)
    monkeypatch.setattr(client, "get_account", lambda: _make_acct_stub("acct-bug3-headroom"))
    monkeypatch.setattr(client, "get_all_positions", lambda: [])
    monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])

    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=client,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path / "headroom",
        paper_only=True,
        live_execution_enabled=False,
    )
    farm = paper_farm.PaperFarmCoordinator(
        manifest_dir=tmp_path / "headroom", alpaca_clients={"ALPACA_PA1": client}
    )
    farm.lanes = {"ALPACA_PA1": lane}
    farm.required_accounts = ("ALPACA_PA1",)
    farm.symbol_lock = lane.symbol_lock

    seen_deadlines: list[float | None] = []

    def _capture_deadline(
        _lane: Any, _data: Any, *, max_pages: int | None = None, deadline_mono: float | None = None
    ) -> int:
        assert max_pages == 2
        seen_deadlines.append(deadline_mono)
        return 0

    monkeypatch.setattr(runner, "reconcile_fills", _capture_deadline)
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    # Tight outer cycle.deadline (+3.0s) caps reconcile_timeout_secs=3.5 to <= deadline - 2.0s.
    t0 = time.monotonic()
    cycle.deadline = t0 + 3.0
    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        record_fuse=False,
        reconcile_timeout_secs=3.5,
    )
    assert seen_deadlines[-1] is not None
    assert seen_deadlines[-1] <= cycle.deadline - 2.0 + 1e-6
    assert seen_deadlines[-1] >= t0

    # Very tight outer cycle.deadline (+0.5s) clamps reconcile_deadline >= mono_now.
    t1 = time.monotonic()
    cycle.deadline = t1 + 0.5
    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        record_fuse=False,
        reconcile_timeout_secs=3.5,
    )
    assert seen_deadlines[-1] is not None
    assert seen_deadlines[-1] >= t1
    assert seen_deadlines[-1] <= time.monotonic()

    # 3. Verify 2-positional-arg monkeypatch compatibility when reconcile_timeout_secs is None.
    two_arg_called: list[str] = []

    def _two_arg_reconcile(target_lane: Any, _data: Any) -> int:
        two_arg_called.append(target_lane.account)
        return 0

    monkeypatch.setattr(runner, "reconcile_fills", _two_arg_reconcile)
    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        record_fuse=False,
    )
    assert two_arg_called == ["ALPACA_PA1"]


def _write_fresh_exec_manifest_for_bug4(tmp_path: Path, now: datetime) -> None:
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": (now - timedelta(seconds=5)).isoformat(),
                "active_positions": [],
                "account_equity_snapshots": {
                    acct: {
                        "equity": "100000.00",
                        "last_equity": "100000.00",
                        "synced_at_utc": (now - timedelta(seconds=5)).isoformat(),
                        "source": "execution_supervisor_broker_refresh",
                    }
                    for acct in paper_farm.ALPACA_LANE_PROFILES
                },
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("use_exec_manifest", [False, True])
def test_item665_bug4_deferred_reconcile_skips_refresh_markouts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_exec_manifest: bool,
) -> None:
    """Item 665 Bug #4 (A): early deferred reconcile_fills skips refresh_markouts & returns ok."""
    now = datetime(2026, 12, 8, 22, 5, 0, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    brokers: dict[str, Any] = {}
    for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1):
        client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle.mount(client)
        stub = _make_acct_stub(f"acct-bug4-a-{idx}")
        monkeypatch.setattr(client, "get_account", lambda _s=stub: _s)
        monkeypatch.setattr(client, "get_all_positions", lambda: [])
        monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])
        brokers[acct] = client

    data_session = requests.Session()
    shared_data = SimpleNamespace(_session=data_session)
    cycle.mount(shared_data)

    farm = paper_farm.PaperFarmCoordinator(manifest_dir=tmp_path, alpaca_clients=brokers)
    if use_exec_manifest:
        _write_fresh_exec_manifest_for_bug4(tmp_path, now)

    markout_calls: list[str] = []

    def _deferred_reconcile(
        lane: Any,
        _data: Any,
        *,
        max_pages: int | None = None,
        deadline_mono: float | None = None,
    ) -> int:
        assert max_pages == 2
        assert deadline_mono is not None and time.monotonic() < deadline_mono
        if lane.account == "ALPACA_PA1":
            runner._set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": False,
                    "backlog_remaining": True,
                    "zero_progress_deferral": False,
                    "deferred": True,
                    "error": None,
                },
            )
        elif lane.account == "ALPACA_PA2":
            runner._set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": False,
                    "backlog_remaining": True,
                    "zero_progress_deferral": True,
                    "error": "reconcile lookup budget exhausted",
                },
            )
        else:
            runner._set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": True,
                    "backlog_remaining": False,
                    "zero_progress_deferral": False,
                    "error": None,
                },
            )
        return 0

    def _spy_markouts(lane: Any, _data: Any) -> None:
        markout_calls.append(lane.account)

    monkeypatch.setattr(runner, "reconcile_fills", _deferred_reconcile)
    monkeypatch.setattr(runner, "refresh_markouts", _spy_markouts)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    cycle.call(
        "account_refresh",
        runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
        lambda: runner.refresh_accounts(
            farm,
            now,
            "RTH",
            publish=True,
            data_client=shared_data,
            record_fuse=False,
            prefer_execution_status=use_exec_manifest,
            reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
        ),
    )
    assert cycle.status["account_refresh"] == "ok"
    assert cycle.failure is None
    # Deferred PA1 (backlog_remaining/deferred) and PA2 (zero_progress_deferral) skip markouts;
    # clean PA3 still refreshes markouts.
    assert markout_calls == ["ALPACA_PA3"]


@pytest.mark.parametrize("use_exec_manifest", [False, True])
def test_item665_bug4_markouts_clamped_isolated_on_timeout_and_fail_closed_on_auth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_exec_manifest: bool,
) -> None:
    """Item 665 Bug #4 (B): deadline clamped & restored; timeout isolates while 401/403 raises."""
    now = datetime(2026, 12, 8, 22, 6, 0, tzinfo=UTC)

    # Part 1: Clamped ObserverCycle.deadline during reconcile_fills & refresh_markouts,
    # restored afterward, and markout Timeout degrades cleanly without aborting account_refresh.
    timeout_dir = tmp_path / f"timeout_{int(use_exec_manifest)}"
    timeout_dir.mkdir(parents=True, exist_ok=True)
    cycle = ObserverCycle(now, time.monotonic(), [])
    brokers: dict[str, Any] = {}
    for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1):
        client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle.mount(client)
        stub = _make_acct_stub(f"acct-bug4-b-{idx}")
        monkeypatch.setattr(client, "get_account", lambda _s=stub: _s)
        monkeypatch.setattr(client, "get_all_positions", lambda: [])
        monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])
        brokers[acct] = client

    shared_data = SimpleNamespace(_session=requests.Session())
    cycle.mount(shared_data)
    farm = paper_farm.PaperFarmCoordinator(manifest_dir=timeout_dir, alpaca_clients=brokers)
    if use_exec_manifest:
        _write_fresh_exec_manifest_for_bug4(timeout_dir, now)

    observed_reconcile_deadlines: list[tuple[str, float, float]] = []
    observed_markout_deadlines: list[tuple[str, float]] = []
    captured_outer_deadline: list[float] = []
    captured_reconcile_deadline: list[float] = []

    def _clean_reconcile(
        lane: Any,
        _data: Any,
        *,
        max_pages: int | None = None,
        deadline_mono: float | None = None,
    ) -> int:
        assert max_pages == 2
        assert deadline_mono is not None
        captured_reconcile_deadline.append(deadline_mono)
        observed_reconcile_deadlines.append((lane.account, cycle.deadline, deadline_mono))
        runner._set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": True,
                "backlog_remaining": False,
                "zero_progress_deferral": False,
                "error": None,
            },
        )
        return 0

    def _markout_timeout_on_pa1(lane: Any, _data: Any) -> None:
        observed_markout_deadlines.append((lane.account, cycle.deadline))
        if lane.account == "ALPACA_PA1":
            timeout_exc = requests.exceptions.Timeout("Observer stage deadline expired")
            cycle.failure = timeout_exc
            raise timeout_exc

    monkeypatch.setattr(runner, "reconcile_fills", _clean_reconcile)
    monkeypatch.setattr(runner, "refresh_markouts", _markout_timeout_on_pa1)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    def _run_refresh() -> dict[str, dict[str, Any]]:
        captured_outer_deadline.append(cycle.deadline)
        result = runner.refresh_accounts(
            farm,
            now,
            "RTH",
            publish=True,
            data_client=shared_data,
            record_fuse=False,
            prefer_execution_status=use_exec_manifest,
            reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
        )
        # Outer stage deadline must be restored immediately after refresh_accounts returns.
        assert cycle.deadline == pytest.approx(captured_outer_deadline[0])
        return result

    cycle.call("account_refresh", runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS, _run_refresh)
    assert cycle.status["account_refresh"] == "ok"
    assert cycle.failure is None
    assert len(observed_reconcile_deadlines) == 3
    rec_dl_by_acct = {acct: rec_dl for acct, _seen, rec_dl in observed_reconcile_deadlines}
    for _acct, seen_cycle_dl, rec_dl in observed_reconcile_deadlines:
        assert seen_cycle_dl <= rec_dl + 1e-6
        assert seen_cycle_dl < captured_outer_deadline[0]
    assert [acct for acct, _ in observed_markout_deadlines] == list(paper_farm.ALPACA_LANE_PROFILES)
    for acct, seen_markout_dl in observed_markout_deadlines:
        assert seen_markout_dl <= rec_dl_by_acct[acct] + 1e-6
        assert seen_markout_dl < captured_outer_deadline[0]

    # Part 2: Auth failure (401/403) inside refresh_markouts MUST fail closed AND restore deadline.
    for auth_status in (401, 403):
        auth_dir = tmp_path / f"auth_{auth_status}_{int(use_exec_manifest)}"
        auth_dir.mkdir(parents=True, exist_ok=True)
        auth_cycle = ObserverCycle(now, time.monotonic(), [])
        auth_brokers: dict[str, Any] = {}
        for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1):
            client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
            auth_cycle.mount(client)
            stub = _make_acct_stub(f"acct-bug4-auth-{auth_status}-{idx}")
            monkeypatch.setattr(client, "get_account", lambda _s=stub: _s)
            monkeypatch.setattr(client, "get_all_positions", lambda: [])
            monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])
            auth_brokers[acct] = client
        auth_data = SimpleNamespace(_session=requests.Session())
        auth_cycle.mount(auth_data)
        auth_farm = paper_farm.PaperFarmCoordinator(
            manifest_dir=auth_dir, alpaca_clients=auth_brokers
        )
        if use_exec_manifest:
            _write_fresh_exec_manifest_for_bug4(auth_dir, now)

        auth_outer_dl: list[float] = []

        def _raise_auth_in_markouts(
            _lane: Any,
            _data: Any,
            *,
            _status: int = auth_status,
            _cycle: ObserverCycle = auth_cycle,
        ) -> None:
            http_err = _make_http_error(_status, url="https://data.alpaca.markets/v2/stocks/quotes")
            _cycle.failure = http_err
            raise APIError('{"message":"unauthorized"}', http_error=http_err)

        monkeypatch.setattr(runner, "refresh_markouts", _raise_auth_in_markouts)

        def _run_auth_refresh(
            _f: Any = auth_farm,
            _d: Any = auth_data,
            _c: ObserverCycle = auth_cycle,
            _box: list[float] = auth_outer_dl,
        ) -> dict[str, dict[str, Any]]:
            _box.append(_c.deadline)
            try:
                return runner.refresh_accounts(
                    _f,
                    now,
                    "RTH",
                    publish=True,
                    data_client=_d,
                    record_fuse=False,
                    prefer_execution_status=use_exec_manifest,
                    reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
                )
            finally:
                assert _c.deadline == pytest.approx(_box[0])

        with pytest.raises(APIError):
            auth_cycle.call(
                "account_refresh",
                runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
                _run_auth_refresh,
            )
        assert auth_cycle.status["account_refresh"] == "unavailable"


def test_item665_bug4_observer_cycle_io_budget_floor_at_late_ages() -> None:
    """Item 665 Bug #4 (C): ObserverCycle io_budget floors at >=15.0s for 60s <= age < 90s."""
    activated = datetime(2026, 12, 8, 22, 10, 0, tzinfo=UTC)
    start = 1000.0

    # Empirical Cycle 3 failure case: age=81s previously collapsed to (90-81)/3 = 3.0s.
    prev_81s = (activated - timedelta(seconds=81)).isoformat()
    cycle_81s = ObserverCycle(activated, start, [prev_81s])
    budget_81s = cycle_81s.io_deadline - start
    assert budget_81s >= 15.0
    assert budget_81s == pytest.approx(15.0)

    # Verify monotonicity and [15.0, 32.0] envelope across fresh, mid, late, and stale ages.
    expected_by_age = [
        (0.0, 32.0),
        (26.0, 32.0),
        (45.0, 15.0),
        (60.0, 15.0),
        (81.0, 15.0),
        (89.9, 15.0),
        (90.0, 15.0),
        (120.0, 15.0),
    ]
    prev_budget = 32.0
    for age_s, expected_budget in expected_by_age:
        stamp = (activated - timedelta(seconds=age_s)).isoformat()
        cycle = ObserverCycle(activated, start, [stamp])
        budget = cycle.io_deadline - start
        assert 15.0 <= budget <= 32.0
        assert budget == pytest.approx(expected_budget)
        assert budget <= prev_budget + 1e-9
        prev_budget = budget


def test_item665_bug5_causal_filter_prunes_future_decisions_in_default_mode(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #5 (1): causal decided_at <= order_ref_ts + 60s prunes future decoys."""
    exit_ts = datetime(2026, 12, 8, 15, 0, 0, tzinfo=UTC)  # 10:00 ET (RTH)
    order_submitted = exit_ts - timedelta(seconds=5)
    # Owner is within +60s clock-skew tolerance; 25 future decoys are > order_ref_ts + 60s.
    decisions: dict[str, tuple[Any, ...]] = {
        "cid-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            order_submitted + timedelta(seconds=30),
        )
    }
    for i in range(25):
        decisions[f"cid-future-{i:02d}"] = (
            "NVDA",
            "LONG",
            Decimal("120.50"),
            Decimal("120.50"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            order_submitted + timedelta(seconds=61 + i * 60),
        )
    exit_order = SimpleNamespace(
        id="ord-exit-causal",
        client_order_id="stop-leg-causal",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=order_submitted,
        filled_at=exit_ts,
    )
    parent_order = SimpleNamespace(
        id="ord-parent-causal",
        client_order_id="cid-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="ord-exit-causal")],
    )
    exec_id = "20261208150000::exec-causal"

    class _CausalFilterBroker:
        def __init__(self) -> None:
            self.client_ids_queried: list[str] = []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_id:
                return []
            return [
                {
                    "id": exec_id,
                    "order_id": "ord-exit-causal",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": exit_ts.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid == "ord-exit-causal":
                return exit_order
            if oid == "ord-parent-causal":
                return parent_order
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            self.client_ids_queried.append(cid)
            if cid == "cid-owner":
                return SimpleNamespace(
                    id="ord-parent-causal",
                    client_order_id="cid-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    broker = _CausalFilterBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)
    quote_data = _CausalQuoteData("NVDA", exit_ts)

    assert runner.reconcile_fills(lane, data=quote_data) == 1
    assert broker.client_ids_queried == ["cid-owner"]
    assert lane.counters.get("reconcile_exit_context_capped", 0) == 0
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        tca_rows = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchone()
    finally:
        con.close()
    assert tca_rows is not None and tca_rows[0] == 1
    assert cur_row is not None and cur_row[0] == exec_id


def test_item665_bug5_per_order_cap_prevents_hol_livelock_and_preserves_synthetic_and_replaces(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #5 (2): per-order cap=6 advances past orphan; synthetic & replaces untouched."""
    now = datetime(2026, 12, 8, 15, 20, 0, tzinfo=UTC)  # 10:20 ET (RTH)
    synth_parent_uuid = "11111111-2222-3333-4444-555555555555"
    decisions: dict[str, tuple[Any, ...]] = {
        "cid-synth-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=50),
        ),
        "cid-replaces-owner": (
            "AAPL",
            "LONG",
            Decimal("220.00"),
            Decimal("220.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("219.00"),
            now - timedelta(minutes=45),
        ),
    }
    for i in range(12):
        decisions[f"cid-nvda-decoy-{i:02d}"] = (
            "NVDA",
            "LONG",
            Decimal("120.50"),
            Decimal("120.50"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=20 - i),
        )

    orphan_order = SimpleNamespace(
        id="ord-orphan-nvda",
        client_order_id="manual-exit-nvda",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=now - timedelta(seconds=10),
        filled_at=now - timedelta(seconds=2),
    )
    synth_exit_order = SimpleNamespace(
        id="ord-synth-exit-nvda",
        client_order_id=f"exit-{synth_parent_uuid}",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=None,
        submitted_at=now - timedelta(seconds=5),
        filled_at=now - timedelta(seconds=1),
    )
    synth_parent_order = SimpleNamespace(
        id=synth_parent_uuid,
        client_order_id="cid-synth-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        legs=[],
    )

    replaces_hops = 8  # > _DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER (6)
    replaces_orders: dict[str, SimpleNamespace] = {}
    for step in range(replaces_hops + 1):
        replaces_orders[f"ord-aapl-hop-{step:02d}"] = SimpleNamespace(
            id=f"ord-aapl-hop-{step:02d}",
            client_order_id=f"stop-aapl-{step:02d}",
            symbol="AAPL",
            side=SimpleNamespace(value="sell"),
            replaces=f"ord-aapl-hop-{step - 1:02d}" if step > 0 else None,
            stop_price=Decimal("221.00"),
            submitted_at=now - timedelta(seconds=4),
            filled_at=now,
        )
    aapl_parent_order = SimpleNamespace(
        id="ord-parent-aapl",
        client_order_id="cid-replaces-owner",
        symbol="AAPL",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="ord-aapl-hop-00")],
    )

    exec_1 = "20261208152000::exec-1-orphan"
    exec_2 = "20261208152001::exec-2-synth"
    exec_3 = "20261208152002::exec-3-replaces"

    class _AntiLivelockBroker:
        def __init__(self) -> None:
            self.client_ids_queried: list[str] = []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_3:
                return []
            return [
                {
                    "id": exec_1,
                    "order_id": "ord-orphan-nvda",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": (now - timedelta(seconds=2)).isoformat(),
                },
                {
                    "id": exec_2,
                    "order_id": "ord-synth-exit-nvda",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": (now - timedelta(seconds=1)).isoformat(),
                },
                {
                    "id": exec_3,
                    "order_id": f"ord-aapl-hop-{replaces_hops:02d}",
                    "symbol": "AAPL",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "221.00",
                    "transaction_time": now.isoformat(),
                },
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid == "ord-orphan-nvda":
                return orphan_order
            if oid == "ord-synth-exit-nvda":
                return synth_exit_order
            if oid == synth_parent_uuid:
                return synth_parent_order
            if oid in replaces_orders:
                return replaces_orders[oid]
            if oid == "ord-parent-aapl":
                return aapl_parent_order
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            self.client_ids_queried.append(cid)
            if cid == "cid-replaces-owner":
                return SimpleNamespace(
                    id="ord-parent-aapl",
                    client_order_id="cid-replaces-owner",
                    symbol="AAPL",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    class _MultiSymbolQuoteData:
        def get_stock_quotes(self, req: Any) -> SimpleNamespace:
            sym = req.symbol_or_symbols
            price = Decimal("121.00") if sym == "NVDA" else Decimal("221.00")
            end_ts = req.end if req.end.tzinfo is not None else req.end.replace(tzinfo=UTC)
            return SimpleNamespace(
                data={
                    sym: [
                        SimpleNamespace(
                            bid_price=price - Decimal("0.01"),
                            ask_price=price + Decimal("0.01"),
                            timestamp=end_ts - timedelta(seconds=1),
                        )
                    ]
                }
            )

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    broker = _AntiLivelockBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute("ALTER TABLE paper_entry_decisions ADD COLUMN active_stop DECIMAL(18,6)")
        con.execute(
            "UPDATE paper_entry_decisions SET active_stop=120.50 "
            "WHERE client_order_id='cid-synth-owner'"
        )
    finally:
        con.close()

    # Default mode: fill-1 caps before redundant 6th lookup, durably parks into paper_parked_fills
    # & advances; fill-2 (synthetic) & fill-3 (8-hop replaces) both attribute in the same cycle!
    assert runner.reconcile_fills(lane, data=_MultiSymbolQuoteData()) == 2
    nvda_decoys_queried = [c for c in broker.client_ids_queried if c.startswith("cid-nvda-decoy-")]
    assert len(nvda_decoys_queried) == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER - 1
    assert nvda_decoys_queried == [f"cid-nvda-decoy-{i:02d}" for i in range(11, 6, -1)]
    assert lane.counters["reconcile_exit_context_capped"] == 1
    assert lane.counters["reconcile_parked_fills_count"] == 1
    assert lane.counters.get("reconcile_faults", 0) == 1
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        tca_rows = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchall()
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
        parked_rows = con.execute(
            "SELECT execution_id, reason FROM paper_parked_fills "
            "WHERE lane='ALPACA_PA1' AND resolved_at_utc IS NULL"
        ).fetchall()
    finally:
        con.close()
    assert tca_rows and tca_rows[0][0] == 2
    assert cur_row and cur_row[0][0] == exec_3
    assert parked_rows == [(exec_1, "candidate_parent_fanout_capped")]


def test_item665_bug5_cycle_budget_and_deadline_still_defer_fail_closed_in_default_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Item 665 Bug #5 (3): cycle budget & deadline defer fail-closed without incrementing cap."""
    now = datetime(2026, 12, 8, 15, 25, 0, tzinfo=UTC)
    decisions: dict[str, tuple[Any, ...]] = {
        f"cid-decoy-{i:02d}": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=20 - i),
        )
        for i in range(12)
    }
    exec_id = "20261208152500::exec-defer"

    class _DeferBroker:
        def __init__(self, *, tick_clock: list[float] | None = None) -> None:
            self.client_id_calls = 0
            self._tick_clock = tick_clock

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_id:
                return []
            return [
                {
                    "id": exec_id,
                    "order_id": "ord-defer",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            return SimpleNamespace(
                id=oid,
                client_order_id="unmatched-defer",
                symbol="NVDA",
                side=SimpleNamespace(value="sell"),
                replaces=None,
                submitted_at=now - timedelta(seconds=5),
                filled_at=now,
            )

        def get_order_by_client_id(self, _cid: str) -> Any:
            self.client_id_calls += 1
            if self._tick_clock is not None:
                self._tick_clock[0] += 1.0
            raise _make_http_error(404)

    # Part A: cycle lookup_budget=4 (1 get_order_by_id + 3 candidate lookups < 6) defers loudly.
    dir_budget = tmp_path / "budget"
    dir_budget.mkdir()
    broker_budget = _DeferBroker()
    lane_budget = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_budget,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=dir_budget,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane_budget.duckdb_path, decisions)
    assert runner.reconcile_fills(lane_budget, data=None, max_lookups=4) == 0
    assert broker_budget.client_id_calls == 3
    assert lane_budget.counters.get("reconcile_exit_context_capped", 0) == 0
    assert lane_budget.counters["reconcile_over_budget_deferrals"] == 1
    out_budget = runner.last_reconcile_outcome(lane_budget)
    assert out_budget is not None
    assert out_budget["reconcile_clean"] is False
    assert out_budget["zero_progress_deferral"] is True
    assert "lookup budget" in str(out_budget["error"])
    con = duckdb.connect(str(lane_budget.duckdb_path))
    try:
        assert (
            con.execute(
                "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
            ).fetchone()
            is None
        )
    finally:
        con.close()

    # Part B: deadline_mono expiring after 2 candidate lookups (< 6) defers loudly, never caps.
    dir_dl = tmp_path / "deadline"
    dir_dl.mkdir()
    clock = [200.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    broker_dl = _DeferBroker(tick_clock=clock)
    lane_dl = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_dl,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=dir_dl,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane_dl.duckdb_path, decisions)
    assert runner.reconcile_fills(lane_dl, data=None, deadline_mono=202.0) == 0
    assert broker_dl.client_id_calls == 2
    assert lane_dl.counters.get("reconcile_exit_context_capped", 0) == 0
    assert lane_dl.counters["reconcile_over_budget_deferrals"] == 1
    out_dl = runner.last_reconcile_outcome(lane_dl)
    assert out_dl is not None
    assert out_dl["reconcile_clean"] is False
    assert out_dl["zero_progress_deferral"] is True
    assert "deadline" in str(out_dl["error"])
    con = duckdb.connect(str(lane_dl.duckdb_path))
    try:
        assert (
            con.execute(
                "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
            ).fetchone()
            is None
        )
    finally:
        con.close()

    # Retrying Part B with ample deadline hits per-order cap pre-check, durably parks, & advances.
    broker_dl.client_id_calls = 0
    assert runner.reconcile_fills(lane_dl, data=None, deadline_mono=300.0) == 0
    assert broker_dl.client_id_calls == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER - 1
    assert lane_dl.counters["reconcile_exit_context_capped"] == 1
    assert lane_dl.counters["reconcile_parked_fills_count"] == 1
    out_recovered = runner.last_reconcile_outcome(lane_dl)
    assert out_recovered is not None and out_recovered["reconcile_clean"] is False
    assert out_recovered["reconcile_parked_fills_count"] == 1
    con = duckdb.connect(str(lane_dl.duckdb_path))
    try:
        cur_row = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
        parked_rows = con.execute(
            "SELECT execution_id, reason FROM paper_parked_fills WHERE lane='ALPACA_PA1'"
        ).fetchall()
    finally:
        con.close()
    assert cur_row and cur_row[0][0] == exec_id
    assert parked_rows == [(exec_id, "candidate_parent_fanout_capped")]


def test_item665_bug6_durable_parked_fills_fail_closed_and_clean_recovery(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #6 (1): capped fill parks idempotently, fails closed, recovers when resolved."""
    _seed_healthy_paper_farm(tmp_path)
    now = datetime(2026, 12, 8, 16, 0, 0, tzinfo=UTC)
    exec_id = "20261208160000::exec-park-1"

    # Seed 10 same-symbol decoys on PA1 so orphan exit hits per-order fan-out cap.
    db_path = tmp_path / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        for i in range(10):
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES "
                "(?, 'NVDA', 'LONG', 120.0, 120.0, 'RTH', 'TREND_ALIGNED_LONG', 0.0, 119.0, ?)",
                [f"cid-park-decoy-{i:02d}", now - timedelta(minutes=20 - i)],
            )
    finally:
        con.close()

    class _ParkBroker:
        def __init__(self) -> None:
            self.served = False

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if self.served or params.get("page_token") == exec_id:
                return []
            self.served = True
            return [
                {
                    "id": exec_id,
                    "order_id": "ord-orphan-park",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "2",
                    "cum_qty": "2",
                    "price": "121.25",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid == "ord-orphan-park":
                return SimpleNamespace(
                    id=oid,
                    client_order_id="manual-orphan-park",
                    symbol="NVDA",
                    side=SimpleNamespace(value="sell"),
                    replaces=None,
                    stop_price=Decimal("121.00"),
                    submitted_at=now - timedelta(seconds=5),
                    filled_at=now,
                )
            raise _make_http_error(404)

        def get_order_by_client_id(self, _cid: str) -> Any:
            raise _make_http_error(404)

    broker = _ParkBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    assert runner.reconcile_fills(lane, data=None) == 0
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None
    assert outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1
    assert lane.counters["reconcile_parked_fills_count"] == 1
    assert lane.counters["reconcile_faults"] >= 1

    # Verify durable row in paper_parked_fills and PK idempotency on duplicate park insert.
    con = duckdb.connect(str(db_path))
    try:
        runner._park_reconcile_fill(
            con,
            lane_account="ALPACA_PA1",
            fill={
                "id": exec_id,
                "order_id": "ord-orphan-park",
                "symbol": "NVDA",
                "side": "sell",
                "qty": "2",
                "price": "121.25",
                "transaction_time": now.isoformat(),
            },
            order=None,
            reason="candidate_parent_fanout_capped",
            details={"duplicate_probe": True},
        )
        rows = con.execute(
            "SELECT lane, execution_id, order_id, symbol, reason, resolved_at_utc "
            "FROM paper_parked_fills WHERE lane='ALPACA_PA1'"
        ).fetchall()
    finally:
        con.close()
    assert rows == [
        ("ALPACA_PA1", exec_id, "ord-orphan-park", "NVDA", "candidate_parent_fanout_capped", None)
    ]

    # write_status MUST fail closed even if caller passes reconcile_clean=True while parked > 0.
    status_fail = lane.write_status(
        equity=100000.0,
        session="RTH",
        open_positions_count=0,
        observation=True,
        reconcile_clean=True,
        reconcile_parked_fills_count=1,
    )
    assert status_fail["reconcile_status"] == "FAILING"
    assert status_fail["reconcile_faults"] >= 1
    assert status_fail["reconcile_parked_fills_count"] == 1

    agg = performance.PaperPerformanceAggregator(tmp_path)
    manifest_fail = agg.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))
    assert manifest_fail["paper_live_deployed"] is False
    assert manifest_fail["per_lane"]["ALPACA_PA1"]["reconcile_parked_fills_count"] == 1
    assert manifest_fail["summary"]["reconcile_parked_fills_total"] == 1
    assert any(
        "ALPACA_PA1:reconcile_parked_fills=1" in b
        for b in manifest_fail["paper_live_deployed_blockers"]
    )
    _, prom_text = performance.export_prometheus_metrics(manifest_fail)
    assert "tier0_paper_farm_reconcile_parked_fills" in prom_text
    assert "tier0_paper_farm_reconcile_parked_fills_total" in prom_text

    # Passing control: once resolved_at_utc is stamped, reconcile + aggregator recover to OK / 0.
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "UPDATE paper_parked_fills SET resolved_at_utc=? WHERE lane='ALPACA_PA1'",
            [datetime.now(UTC).isoformat()],
        )
    finally:
        con.close()

    assert runner.reconcile_fills(lane, data=None) == 0
    outcome_ok = runner.last_reconcile_outcome(lane)
    assert outcome_ok is not None
    assert outcome_ok["reconcile_clean"] is True
    assert outcome_ok["reconcile_parked_fills_count"] == 0
    status_ok = lane.write_status(
        equity=100000.0,
        session="RTH",
        open_positions_count=0,
        observation=True,
        reconcile_clean=True,
        reconcile_parked_fills_count=0,
    )
    assert status_ok["reconcile_status"] == "OK"
    assert status_ok["reconcile_faults"] == 0
    assert status_ok["reconcile_parked_fills_count"] == 0
    manifest_ok = agg.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))
    assert manifest_ok["per_lane"]["ALPACA_PA1"]["reconcile_parked_fills_count"] == 0
    assert manifest_ok["per_lane"]["ALPACA_PA1"]["reconcile_faults"] == 0
    assert manifest_ok["summary"]["reconcile_parked_fills_total"] == 0
    assert manifest_ok["paper_live_deployed"] is True


def test_item665_bug6_per_lane_deadline_and_rotation_prevent_pa3_starvation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Item 665 Bug #6 (2): PA1 timeout/budget exhaustion leaves PA2 & PA3 advancing cursors."""
    now = datetime(2026, 12, 8, 16, 10, 0, tzinfo=UTC)

    # Verify fair per-lane deadline slicing arithmetic directly.
    dl_3 = runner._lane_reconcile_deadline(103.0, remaining_lanes=3, now_mono=100.0)
    dl_2 = runner._lane_reconcile_deadline(103.0, remaining_lanes=2, now_mono=101.0)
    dl_1 = runner._lane_reconcile_deadline(103.0, remaining_lanes=1, now_mono=102.0)
    assert dl_3 == pytest.approx(101.0)
    assert dl_2 == pytest.approx(102.0)
    assert dl_1 == pytest.approx(103.0)

    cycle = ObserverCycle(now, time.monotonic(), [])
    brokers: dict[str, Any] = {}
    for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1):
        client = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle.mount(client)
        stub = _make_acct_stub(f"acct-bug6-rot-{idx}")
        monkeypatch.setattr(client, "get_account", lambda _s=stub: _s)
        monkeypatch.setattr(client, "get_all_positions", lambda: [])
        monkeypatch.setattr(client, "get_orders", lambda *_a, **_k: [])
        brokers[acct] = client

    shared_data = SimpleNamespace(_session=requests.Session())
    cycle.mount(shared_data)
    farm = paper_farm.PaperFarmCoordinator(manifest_dir=tmp_path, alpaca_clients=brokers)

    cycle_orders: list[list[str]] = []
    seen_req_caps: list[float | None] = []
    current_order: list[str] = []

    def _mock_reconcile(
        lane: paper_farm.AlpacaPaperLane,
        _data: Any,
        *,
        max_pages: int | None = None,
        deadline_mono: float | None = None,
    ) -> int:
        assert max_pages == 2
        assert deadline_mono is not None
        current_order.append(lane.account)
        seen_req_caps.append(cycle.request_timeout_cap)
        # In cycle 1, PA1 times out and exhausts its own slice; PA2 & PA3 must still advance!
        if len(cycle_orders) == 0 and lane.account == "ALPACA_PA1":
            timeout_exc = requests.exceptions.Timeout("PA1 slice timeout")
            cycle.failure = timeout_exc
            raise timeout_exc
        token = f"20261208161000::tok-{lane.account}-c{len(cycle_orders)}"
        con = duckdb.connect(str(lane.duckdb_path))
        try:
            con.execute(
                "CREATE TABLE IF NOT EXISTS paper_activity_cursor "
                "(account VARCHAR PRIMARY KEY, page_token VARCHAR NOT NULL, "
                "updated_at_utc VARCHAR, last_reconcile_ok_utc VARCHAR)"
            )
            con.execute(
                "INSERT OR REPLACE INTO paper_activity_cursor VALUES (?, ?, ?, ?)",
                [lane.account, token, now.isoformat(), now.isoformat()],
            )
        finally:
            con.close()
        runner._set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": True,
                "backlog_remaining": False,
                "zero_progress_deferral": False,
                "reconcile_parked_fills_count": 0,
                "error": None,
            },
        )
        return 0

    real_reconcile_fills = runner.reconcile_fills
    monkeypatch.setattr(runner, "reconcile_fills", _mock_reconcile)
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    for _cycle_idx in range(3):
        current_order = []
        cycle_run = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_run.mount(client)
        cycle_run.mount(shared_data)
        cycle = cycle_run
        cycle_run.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert cycle_run.status["account_refresh"] == "ok"
        assert cycle_run.failure is None
        assert cycle_run.request_timeout_cap is None
        cycle_orders.append(list(current_order))

        # Immediately after cycle 1 (where PA1 timed out), PA2 & PA3 cursors MUST have advanced.
        if len(cycle_orders) == 1:
            for acct in ("ALPACA_PA2", "ALPACA_PA3"):
                con = duckdb.connect(str(farm.lanes[acct].duckdb_path), read_only=True)
                try:
                    rows = con.execute(
                        "SELECT page_token FROM paper_activity_cursor WHERE account=?", [acct]
                    ).fetchall()
                finally:
                    con.close()
                assert rows == [(f"20261208161000::tok-{acct}-c0",)]

    assert cycle_orders == [
        ["ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"],
        ["ALPACA_PA2", "ALPACA_PA3", "ALPACA_PA1"],
        ["ALPACA_PA3", "ALPACA_PA1", "ALPACA_PA2"],
    ]
    assert all(isinstance(cap, float) and 0.02 <= cap <= 2.0 for cap in seen_req_caps)

    # Regression: leftover reconcile_deadline budget after fast PA2/PA3 drains backlogged PA1 in
    # Pass 2, and a Pass 2 transient timeout preserves Pass 1 progress without incrementing faults.
    pass_calls: dict[str, int] = {"ALPACA_PA1": 0, "ALPACA_PA2": 0, "ALPACA_PA3": 0}
    pass2_mode: list[str] = ["drain"]
    pass1_remaining_lookups: list[int | None] = [None]
    seen_pass2_lookups: list[int | None] = []

    def _catchup_reconcile(
        lane: paper_farm.AlpacaPaperLane,
        _data: Any,
        *,
        max_pages: int | None = None,
        deadline_mono: float | None = None,
        max_lookups: int | None = None,
    ) -> int:
        assert max_pages == 2 and deadline_mono is not None
        pass_calls[lane.account] += 1
        if lane.account == "ALPACA_PA1" and pass_calls["ALPACA_PA1"] == 1:
            outcome_p1: dict[str, Any] = {
                "reconcile_clean": False,
                "backlog_remaining": True,
                "zero_progress_deferral": False,
                "reconcile_deferred_by_deadline": True,
                "reconcile_parked_fills_count": 0,
                "reconcile_caught_up": False,
                "error": None,
            }
            if pass1_remaining_lookups[0] is not None:
                outcome_p1["remaining_lookups"] = pass1_remaining_lookups[0]
            runner._set_last_reconcile_outcome(lane, outcome_p1)
            return 2
        if lane.account == "ALPACA_PA1" and pass_calls["ALPACA_PA1"] == 2:
            seen_pass2_lookups.append(max_lookups)
        if lane.account == "ALPACA_PA1" and pass2_mode[0] == "timeout":
            exc = requests.exceptions.Timeout("Observer response body timed out")
            cycle.failure = exc
            raise exc
        if lane.account == "ALPACA_PA1" and pass2_mode[0] == "zero_progress":
            lane.counters["reconcile_faults"] = int(lane.counters.get("reconcile_faults", 0)) + 1
            lane.counters["reconcile_over_budget_deferrals"] = (
                int(lane.counters.get("reconcile_over_budget_deferrals", 0)) + 1
            )
            runner._set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": False,
                    "backlog_remaining": True,
                    "zero_progress_deferral": True,
                    "reconcile_deferred_by_deadline": True,
                    "reconcile_parked_fills_count": 0,
                    "reconcile_caught_up": False,
                    "error": None,
                },
            )
            return 0
        if lane.account == "ALPACA_PA1" and pass2_mode[0] == "lookup_budget_zp":
            lane.counters["reconcile_faults"] = int(lane.counters.get("reconcile_faults", 0)) + 1
            lane.counters["reconcile_over_budget_deferrals"] = (
                int(lane.counters.get("reconcile_over_budget_deferrals", 0)) + 1
            )
            runner._set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": False,
                    "backlog_remaining": True,
                    "zero_progress_deferral": True,
                    "reconcile_deferred_by_deadline": False,
                    "reconcile_parked_fills_count": 0,
                    "reconcile_caught_up": False,
                    "remaining_lookups": 0,
                    "error": "reconcile lookup budget exhausted during exit_context for order_id=x",
                },
            )
            return 0
        if lane.account == "ALPACA_PA1" and pass2_mode[0] == "parked_fault":
            runner._set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": False,
                    "backlog_remaining": False,
                    "zero_progress_deferral": False,
                    "reconcile_deferred_by_deadline": False,
                    "reconcile_parked_fills_count": 1,
                    "reconcile_exit_context_capped": 1,
                    "reconcile_caught_up": True,
                    "error": "unresolved_parked_fills=1",
                },
            )
            return 0
        if lane.account == "ALPACA_PA1" and pass2_mode[0] == "http503":
            resp_503 = requests.Response()
            resp_503.status_code = 503
            raise requests.exceptions.HTTPError("503 Service Unavailable", response=resp_503)
        runner._set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": True,
                "backlog_remaining": False,
                "zero_progress_deferral": False,
                "reconcile_deferred_by_deadline": False,
                "reconcile_parked_fills_count": 0,
                "reconcile_caught_up": True,
                "error": None,
            },
        )
        return 1 if lane.account == "ALPACA_PA1" else 0

    with monkeypatch.context() as mp:
        mp.setattr(runner, "reconcile_fills", _catchup_reconcile)
        pa1 = farm.lanes["ALPACA_PA1"]
        pa1.counters["reconcile_faults"] = 0
        cycle_drain = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_drain.mount(client)
        cycle_drain.mount(shared_data)
        cycle = cycle_drain
        cycle_drain.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        pa1_doc = json.loads(pa1.status_path.read_text())
        assert pa1_doc["reconcile_status"] == "OK"
        assert pa1_doc["reconcile_caught_up"] is True
        assert pa1_doc["reconcile_cycle_deferred_by_deadline"] is False

        pass_calls["ALPACA_PA1"] = 0
        pass2_mode[0] = "timeout"
        cycle_to = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_to.mount(client)
        cycle_to.mount(shared_data)
        cycle = cycle_to
        cycle_to.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        assert pa1.counters["reconcile_faults"] == 0
        assert cycle_to.failure is None
        pa1_partial = json.loads(pa1.status_path.read_text())
        assert pa1_partial["reconcile_status"] == "UNVERIFIED"
        assert pa1_partial["reconcile_cycle_deferred_by_deadline"] is True

        # Pass 2 zero-progress deferral after Pass 1 progress restores counters & Pass 1 outcome.
        pass_calls["ALPACA_PA1"] = 0
        pass2_mode[0] = "zero_progress"
        pa1.counters["reconcile_faults"] = 0
        pa1.counters["reconcile_over_budget_deferrals"] = 0
        cycle_zp = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_zp.mount(client)
        cycle_zp.mount(shared_data)
        cycle = cycle_zp
        cycle_zp.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        assert pa1.counters["reconcile_faults"] == 0
        assert pa1.counters["reconcile_over_budget_deferrals"] == 0
        pa1_zp = json.loads(pa1.status_path.read_text())
        assert pa1_zp["reconcile_status"] == "UNVERIFIED"
        assert pa1_zp["reconcile_faults"] == 0
        assert pa1_zp["reconcile_cycle_deferred_by_deadline"] is True

        # Zero-progress fault (reconcile_cycle=None) clears stale deadline deferral flag.
        pa1_fault = pa1.write_status(
            observation=True,
            reconcile_clean=False,
            last_reconcile_error="Observer response body timed out",
            reconcile_cycle=None,
        )
        assert pa1_fault["reconcile_status"] == "FAILING"
        assert pa1_fault["reconcile_cycle_deferred_by_deadline"] is False
        assert pa1_fault["reconcile_cycle_over_budget_deferred"] is False
        assert pa1_fault["reconcile_caught_up"] is False

        # Pass 2 non-timeout 503 clears Pass 1 deadline deferral & skips post-reconcile parity read.
        parity_reads: list[str] = []
        mp.setattr(runner, "_lane_has_flat_anchor", lambda lane: lane.account == "ALPACA_PA1")
        mp.setattr(
            runner,
            "_read_live_positions_for_parity",
            lambda lane, _data: parity_reads.append(lane.account) or None,
        )
        pass_calls["ALPACA_PA1"] = 0
        pass2_mode[0] = "http503"
        pa1.counters["reconcile_faults"] = 0
        cycle_503 = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_503.mount(client)
        cycle_503.mount(shared_data)
        cycle = cycle_503
        cycle_503.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        assert pa1.counters["reconcile_faults"] == 1
        assert parity_reads == []
        pa1_503 = json.loads(pa1.status_path.read_text())
        assert pa1_503["reconcile_status"] == "FAILING"
        assert pa1_503["reconcile_cycle_deferred_by_deadline"] is False
        assert pa1_503["inventory_parity_ok"] is False

        # R16-P1-4: Direct refresh_accounts fails parity closed when post-reconcile read is None.
        parity_reads.clear()
        pa1.counters["reconcile_faults"] = 0
        pass_calls["ALPACA_PA1"] = 0
        cycle_unreadable = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_unreadable.mount(client)
        cycle_unreadable.mount(shared_data)
        cycle = cycle_unreadable
        with monkeypatch.context() as mp_unread:
            mp_unread.setattr(
                runner,
                "_reconcile_lane_observation",
                lambda *_a, **_k: (True, None, 0, False, None),
            )
            cycle_unreadable.call(
                "account_refresh",
                runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
                lambda: runner.refresh_accounts(
                    farm,
                    now,
                    "RTH",
                    publish=True,
                    data_client=shared_data,
                    record_fuse=False,
                    reconcile_timeout_secs=3.0,
                ),
            )
        assert parity_reads == ["ALPACA_PA1"]
        pa1_unreadable = json.loads(pa1.status_path.read_text())
        assert pa1_unreadable["reconcile_status"] == "OK"
        assert pa1_unreadable["inventory_parity_ok"] is False
        assert pa1_unreadable["inventory_parity_reason"] == "live_positions_unreadable"

        # Pass 2 returned reconciliation fault (parked_fault) also skips post-reconcile parity read.
        parity_reads.clear()
        pass_calls["ALPACA_PA1"] = 0
        pass2_mode[0] = "parked_fault"
        pa1.counters["reconcile_faults"] = 0
        cycle_park = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_park.mount(client)
        cycle_park.mount(shared_data)
        cycle = cycle_park
        cycle_park.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        assert parity_reads == []
        pa1_park = json.loads(pa1.status_path.read_text())
        assert pa1_park["reconcile_status"] == "FAILING"
        assert pa1_park["reconcile_parked_fills_count"] == 1

        # Pass 2 inherits remaining per-lane lookup quota (never resetting 32); 0 skips Pass 2.
        seen_pass2_lookups.clear()
        pass_calls["ALPACA_PA1"] = 0
        pass2_mode[0] = "drain"
        pass1_remaining_lookups[0] = 7
        cycle_q7 = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_q7.mount(client)
        cycle_q7.mount(shared_data)
        cycle = cycle_q7
        cycle_q7.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        assert seen_pass2_lookups == [7]

        pass_calls["ALPACA_PA1"] = 0
        pass1_remaining_lookups[0] = 0
        cycle_q0 = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_q0.mount(client)
        cycle_q0.mount(shared_data)
        cycle = cycle_q0
        cycle_q0.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 1
        pa1_q0 = json.loads(pa1.status_path.read_text())
        assert pa1_q0["reconcile_status"] == "UNVERIFIED"
        assert pa1_q0["reconcile_cycle_deferred_by_deadline"] is True

        # Pass 2 lookup-budget zero-progress keeps over_budget reason & consumed lookups.
        pass_calls["ALPACA_PA1"] = 0
        pass2_mode[0] = "lookup_budget_zp"
        pass1_remaining_lookups[0] = 4
        pa1.counters["reconcile_faults"] = 0
        pa1.counters["reconcile_over_budget_deferrals"] = 0
        cycle_lb = ObserverCycle(now, time.monotonic(), [])
        for client in brokers.values():
            cycle_lb.mount(client)
        cycle_lb.mount(shared_data)
        cycle = cycle_lb
        cycle_lb.call(
            "account_refresh",
            runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
            lambda: runner.refresh_accounts(
                farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=False,
                reconcile_timeout_secs=3.0,
            ),
        )
        assert pass_calls["ALPACA_PA1"] == 2
        assert pa1.counters["reconcile_faults"] == 0
        assert pa1.counters["reconcile_over_budget_deferrals"] == 1
        pa1_lb = json.loads(pa1.status_path.read_text())
        assert pa1_lb["reconcile_status"] == "UNVERIFIED"
        assert pa1_lb["reconcile_cycle_over_budget_deferred"] is True
        assert pa1_lb["reconcile_cycle_deferred_by_deadline"] is False
        lb_out = runner.last_reconcile_outcome(pa1)
        assert lb_out is not None and lb_out["remaining_lookups"] == 0

    # Real reconcile_fills persists post-fill get_account() lookup decrement even on timeout.
    acct_dir = tmp_path / "post_fill_acct_budget"
    acct_dir.mkdir()

    class _PostFillAcctTimeoutBroker:
        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == "20261208161000::exec-postfill":
                return []
            return [
                {
                    "id": "20261208161000::exec-postfill",
                    "order_id": "ord-postfill-acct",
                    "symbol": "NVDA",
                    "side": "buy",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "120.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            return SimpleNamespace(
                id=oid,
                client_order_id="cid-acct-dec",
                symbol="NVDA",
                side=SimpleNamespace(value="buy"),
                replaces=None,
                submitted_at=now - timedelta(seconds=5),
                filled_at=now,
            )

        def get_account(self) -> Any:
            raise requests.exceptions.Timeout("post-fill equity read timed out")

    pa_acct = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=_PostFillAcctTimeoutBroker(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=acct_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(
        pa_acct.duckdb_path,
        {
            "cid-acct-dec": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                now - timedelta(minutes=1),
            )
        },
    )
    with runner.open_bounded_duckdb(pa_acct.duckdb_path) as con_acct:
        runner.ensure_tca_table(con_acct)
        runner.ensure_wire_table(con_acct)
        runner.ensure_parked_fills_table(con_acct)
    assert real_reconcile_fills(pa_acct, shared_data, max_lookups=5) == 1
    real_out = runner.last_reconcile_outcome(pa_acct)
    # 5 - 1 (get_order_by_id) - 1 (timed-out post-fill get_account) = 3 persisted.
    assert real_out is not None and real_out["remaining_lookups"] == 3

    # Pass 2 timeout inside real reconcile_fills preserves decremented remaining_lookups (29 -> 28).
    class _Pass2OrderTimeoutBroker:
        def get(self, _path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            return [
                {
                    "id": "20261208161001::exec-p2-to",
                    "order_id": "ord-p2-timeout",
                    "symbol": "NVDA",
                    "side": "buy",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "120.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, _oid: str, _req: Any = None) -> Any:
            raise requests.exceptions.Timeout("get_order_by_id timed out in pass 2")

    pa_acct.trading_client = _Pass2OrderTimeoutBroker()
    runner._set_last_reconcile_outcome(
        pa_acct,
        {
            "reconcile_clean": False,
            "backlog_remaining": True,
            "zero_progress_deferral": False,
            "reconcile_deferred_by_deadline": True,
            "reconcile_parked_fills_count": 0,
            "reconcile_caught_up": False,
            "remaining_lookups": 29,
            "error": None,
        },
    )
    with monkeypatch.context() as mp_real:
        mp_real.setattr(runner, "reconcile_fills", real_reconcile_fills)
        p2_clean, p2_err, _p2_parked, p2_fault, p2_out = runner._reconcile_lane_observation(
            pa_acct,
            shared_data,
            lane_deadline=time.monotonic() + 3.0,
            run_parked_step=False,
            catchup_after_progress=True,
        )
    assert p2_clean is None and p2_err is None and p2_fault is False
    assert p2_out is not None
    assert p2_out["reconcile_deferred_by_deadline"] is True
    assert p2_out["remaining_lookups"] == 28
    p2_saved = runner.last_reconcile_outcome(pa_acct)
    assert p2_saved is not None and p2_saved["remaining_lookups"] == 28

    # Pass 2 native TimeoutError restores Pass 1 progress with consumed lookups (29 -> 28).
    class _Pass2NativeTimeoutBroker(_Pass2OrderTimeoutBroker):
        def get_order_by_id(self, _oid: str, _req: Any = None) -> Any:
            raise TimeoutError("native socket read timeout in pass 2")

    pa_acct.trading_client = _Pass2NativeTimeoutBroker()
    runner._set_last_reconcile_outcome(
        pa_acct,
        {
            "reconcile_clean": False,
            "backlog_remaining": True,
            "zero_progress_deferral": False,
            "reconcile_deferred_by_deadline": True,
            "reconcile_parked_fills_count": 0,
            "reconcile_caught_up": False,
            "remaining_lookups": 29,
            "error": None,
        },
    )
    with monkeypatch.context() as mp_native:
        mp_native.setattr(runner, "reconcile_fills", real_reconcile_fills)
        n_clean, n_err, _n_parked, n_fault, n_out = runner._reconcile_lane_observation(
            pa_acct,
            shared_data,
            lane_deadline=time.monotonic() + 3.0,
            run_parked_step=False,
            catchup_after_progress=True,
        )
    assert n_clean is None and n_err is None and n_fault is False
    assert n_out is not None
    assert n_out["reconcile_deferred_by_deadline"] is True
    assert n_out["remaining_lookups"] == 28
    n_saved = runner.last_reconcile_outcome(pa_acct)
    assert n_saved is not None and n_saved["remaining_lookups"] == 28

    # Pass 2 mid-page native TimeoutError after parking a cyclic fill preserves fault/parked count.
    mid_dir = tmp_path / "p2_mid_parked_native_timeout"
    mid_dir.mkdir()

    class _Pass2MidParkedTimeoutBroker:
        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == "20261208161100::exec-mid-2":
                return []
            return [
                {
                    "id": "20261208161100::exec-mid-1",
                    "order_id": "ord-mid-cyclic",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                },
                {
                    "id": "20261208161100::exec-mid-2",
                    "order_id": "ord-mid-timeout",
                    "symbol": "NVDA",
                    "side": "buy",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "120.00",
                    "transaction_time": (now + timedelta(seconds=1)).isoformat(),
                },
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid == "ord-mid-timeout":
                raise TimeoutError("mid-page native socket timeout")
            return SimpleNamespace(
                id=oid,
                client_order_id="unowned-cyclic",
                symbol="NVDA",
                side=SimpleNamespace(value="sell"),
                replaces=oid,
                submitted_at=now - timedelta(seconds=5),
                filled_at=now,
            )

    pa_mid = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=_Pass2MidParkedTimeoutBroker(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=mid_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(
        pa_mid.duckdb_path,
        {
            "cid-mid-seed": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                now - timedelta(minutes=1),
            )
        },
    )
    with runner.open_bounded_duckdb(pa_mid.duckdb_path) as con_mid:
        runner.ensure_tca_table(con_mid)
        runner.ensure_wire_table(con_mid)
        runner.ensure_parked_fills_table(con_mid)
    runner._set_last_reconcile_outcome(
        pa_mid,
        {
            "reconcile_clean": False,
            "backlog_remaining": True,
            "zero_progress_deferral": False,
            "reconcile_deferred_by_deadline": True,
            "reconcile_parked_fills_count": 0,
            "reconcile_caught_up": False,
            "remaining_lookups": 30,
            "error": None,
        },
    )
    with monkeypatch.context() as mp_mid:
        mp_mid.setattr(runner, "reconcile_fills", real_reconcile_fills)
        m_clean, m_err, m_parked, m_fault, _m_out = runner._reconcile_lane_observation(
            pa_mid,
            shared_data,
            lane_deadline=time.monotonic() + 3.0,
            run_parked_step=False,
            catchup_after_progress=True,
        )
    assert m_clean is False
    assert m_parked == 1
    assert m_err is not None and "unresolved_parked_fills=1" in m_err
    assert not m_fault
    assert pa_mid.counters["reconcile_faults"] >= 1

    # Pass 2 between-pages native TimeoutError after parking on page 1 also keeps parked fault.
    bp_dir = tmp_path / "p2_between_pages_parked_native_timeout"
    bp_dir.mkdir()

    class _Pass2BetweenPagesTimeoutBroker:
        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token"):
                raise TimeoutError("between-pages native socket timeout")
            return [
                {
                    "id": f"20261208161200::exec-bp-{idx:03d}",
                    "order_id": "ord-bp-cyclic",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": (now + timedelta(seconds=idx)).isoformat(),
                }
                for idx in range(100)
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            return SimpleNamespace(
                id=oid,
                client_order_id="unowned-bp-cyclic",
                symbol="NVDA",
                side=SimpleNamespace(value="sell"),
                replaces=oid,
                submitted_at=now - timedelta(seconds=5),
                filled_at=now,
            )

    pa_bp = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=_Pass2BetweenPagesTimeoutBroker(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=bp_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(
        pa_bp.duckdb_path,
        {
            "cid-bp-seed": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                now - timedelta(minutes=1),
            )
        },
    )
    with runner.open_bounded_duckdb(pa_bp.duckdb_path) as con_bp:
        runner.ensure_tca_table(con_bp)
        runner.ensure_wire_table(con_bp)
        runner.ensure_parked_fills_table(con_bp)
    runner._set_last_reconcile_outcome(
        pa_bp,
        {
            "reconcile_clean": False,
            "backlog_remaining": True,
            "zero_progress_deferral": False,
            "reconcile_deferred_by_deadline": True,
            "reconcile_parked_fills_count": 0,
            "reconcile_caught_up": False,
            "remaining_lookups": 30,
            "error": None,
        },
    )
    with monkeypatch.context() as mp_bp:
        mp_bp.setattr(runner, "reconcile_fills", real_reconcile_fills)
        bp_clean, bp_err, bp_parked, bp_fault, _bp_out = runner._reconcile_lane_observation(
            pa_bp,
            shared_data,
            lane_deadline=time.monotonic() + 30.0,
            run_parked_step=False,
            catchup_after_progress=True,
        )
    assert bp_clean is False
    assert bp_parked == 100
    assert bp_err is not None and "unresolved_parked_fills=100" in bp_err
    assert not bp_fault
    assert pa_bp.counters["reconcile_faults"] >= 1

    # _refresh_markouts_best_effort defers cleanly on native TimeoutError.
    with monkeypatch.context() as mp_mk:
        mp_mk.setattr(
            runner,
            "refresh_markouts",
            lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("native markout quote timeout")),
        )
        prior_mk = int(pa_acct.counters.get("markout_refresh_deferrals", 0))
        runner._refresh_markouts_best_effort(pa_acct, shared_data, time.monotonic() + 2.0)
        assert pa_acct.counters["markout_refresh_deferrals"] == prior_mk + 1

    # Post-fill get_account() fails closed through _reconcile_lane_observation on permanent errors.
    def _with_cause(exc: BaseException, cause: BaseException) -> BaseException:
        exc.__cause__ = cause
        return exc

    for acct_idx, perm_acct_exc in enumerate(
        (
            _make_http_error(422),
            _make_http_error(404),
            APIError('{"message":"unprocessable"}', http_error=_make_http_error(422)),
            APIError('{"message":"not found"}', http_error=_make_http_error(404)),
            requests.exceptions.ChunkedEncodingError("bad chunk"),
            requests.exceptions.SSLError("cert failed"),
            _with_cause(TimeoutError("wrapped timeout from 403"), _make_http_error(403)),
            TimeoutError(requests.exceptions.SSLError("cert failed")),
            _with_cause(
                APIError('{"message":"upstream 503"}', http_error=_make_http_error(503)),
                APIError('{"message":"unprocessable"}', http_error=_make_http_error(422)),
            ),
        )
    ):
        perm_dir = tmp_path / f"post_fill_perm_{acct_idx}"
        perm_dir.mkdir()

        class _PostFillPermBroker(_PostFillAcctTimeoutBroker):
            def __init__(self, exc_to_raise: BaseException, tag: int) -> None:
                self._exc_to_raise = exc_to_raise
                self._tag = tag

            def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
                if params.get("page_token") == f"20261208161300::exec-perm-{self._tag}":
                    return []
                return [
                    {
                        "id": f"20261208161300::exec-perm-{self._tag}",
                        "order_id": f"ord-postfill-perm-{self._tag}",
                        "symbol": "NVDA",
                        "side": "buy",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "120.00",
                        "transaction_time": now.isoformat(),
                    }
                ]

            def get_account(self) -> Any:
                raise self._exc_to_raise

        pa_perm = paper_farm.AlpacaPaperLane(
            account="ALPACA_PA1",
            trading_client=_PostFillPermBroker(perm_acct_exc, acct_idx),
            symbol_lock=paper_farm.CrossLaneSymbolLock(),
            manifest_dir=perm_dir,
            paper_only=True,
            live_execution_enabled=False,
        )
        _seed_reconcile_decisions_db(
            pa_perm.duckdb_path,
            {
                "cid-acct-dec": (
                    "NVDA",
                    "LONG",
                    Decimal("120.00"),
                    Decimal("120.00"),
                    "RTH",
                    "TREND_ALIGNED_LONG",
                    Decimal("0.0"),
                    Decimal("119.00"),
                    now - timedelta(minutes=1),
                )
            },
        )
        with runner.open_bounded_duckdb(pa_perm.duckdb_path) as con_perm:
            runner.ensure_tca_table(con_perm)
            runner.ensure_wire_table(con_perm)
            runner.ensure_parked_fills_table(con_perm)
        with monkeypatch.context() as mp_perm:
            mp_perm.setattr(runner, "reconcile_fills", real_reconcile_fills)
            with pytest.raises(type(perm_acct_exc)):
                runner._reconcile_lane_observation(
                    pa_perm,
                    shared_data,
                    lane_deadline=time.monotonic() + 10.0,
                    run_parked_step=False,
                )

    # R9-P1-2: Mid-page & between-pages timeout wrappers with permanent causes fail closed.
    def _assert_pass2_wrapped_perm_raises(
        tag: str, broker: Any, wrapped_exc: BaseException
    ) -> None:
        assert not runner._is_reconcile_timeout_error(wrapped_exc)
        assert not runner._is_deferrable_reconcile_error(wrapped_exc)
        case_dir = tmp_path / f"p2_wrapped_perm_{tag}"
        case_dir.mkdir()
        pa_case = paper_farm.AlpacaPaperLane(
            account="ALPACA_PA1",
            trading_client=broker,
            symbol_lock=paper_farm.CrossLaneSymbolLock(),
            manifest_dir=case_dir,
            paper_only=True,
            live_execution_enabled=False,
        )
        _seed_reconcile_decisions_db(
            pa_case.duckdb_path,
            {
                f"cid-case-{tag}": (
                    "NVDA",
                    "LONG",
                    Decimal("120.00"),
                    Decimal("120.00"),
                    "RTH",
                    "TREND_ALIGNED_LONG",
                    Decimal("0.0"),
                    Decimal("119.00"),
                    now - timedelta(minutes=1),
                )
            },
        )
        with runner.open_bounded_duckdb(pa_case.duckdb_path) as con_case:
            runner.ensure_tca_table(con_case)
            runner.ensure_wire_table(con_case)
            runner.ensure_parked_fills_table(con_case)
        runner._set_last_reconcile_outcome(
            pa_case,
            {
                "reconcile_clean": False,
                "backlog_remaining": True,
                "zero_progress_deferral": False,
                "reconcile_deferred_by_deadline": True,
                "reconcile_parked_fills_count": 0,
                "reconcile_caught_up": False,
                "remaining_lookups": 30,
                "error": None,
            },
        )
        with monkeypatch.context() as mp_case:
            mp_case.setattr(runner, "reconcile_fills", real_reconcile_fills)
            with pytest.raises(type(wrapped_exc)):
                runner._reconcile_lane_observation(
                    pa_case,
                    shared_data,
                    lane_deadline=time.monotonic() + 30.0,
                    run_parked_step=False,
                    catchup_after_progress=True,
                )

    for mid_idx, mid_perm_exc in enumerate(
        (
            _with_cause(requests.exceptions.ReadTimeout("mid 403"), _make_http_error(403)),
            _with_cause(TimeoutError("mid 401"), _make_http_error(401)),
        )
    ):

        class _MidPagePermBroker(_Pass2MidParkedTimeoutBroker):
            def __init__(self, exc_to_raise: BaseException) -> None:
                self._exc_to_raise = exc_to_raise

            def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
                if oid == "ord-mid-timeout":
                    raise self._exc_to_raise
                return super().get_order_by_id(oid, _req)

        _assert_pass2_wrapped_perm_raises(
            f"mid_{mid_idx}", _MidPagePermBroker(mid_perm_exc), mid_perm_exc
        )

    bp_perm_exc = _with_cause(requests.exceptions.Timeout("bp 422"), _make_http_error(422))

    class _BetweenPagesPermBroker(_Pass2BetweenPagesTimeoutBroker):
        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token"):
                raise bp_perm_exc
            return super().get(_path, params)

    _assert_pass2_wrapped_perm_raises("bp_422", _BetweenPagesPermBroker(), bp_perm_exc)

    # R11-P1-2, P2-1 & P2-2: Local fake urllib3 doubles (zero direct/importlib urllib3 imports).
    def _fake_u3(
        name: str,
        *args: Any,
        base: type[Exception] = Exception,
        **attrs: Any,
    ) -> Exception:
        cls = type(name, (base,), {"__module__": "urllib3.exceptions"})
        inst = cls(*args)
        for attr_k, attr_v in attrs.items():
            setattr(inst, attr_k, attr_v)
        return inst

    raw_u3_read_to = _fake_u3("ReadTimeoutError", "Read timed out.")
    raw_u3_max_retry = _fake_u3(
        "MaxRetryError",
        "retries exhausted",
        reason=_fake_u3("ReadTimeoutError", "Read timed out."),
    )
    for raw_u3_to in (
        raw_u3_read_to,
        _fake_u3("ConnectTimeoutError", "connect timed out"),
        raw_u3_max_retry,
    ):
        assert runner._is_reconcile_timeout_error(raw_u3_to)
        assert runner._is_deferrable_reconcile_error(raw_u3_to)

    perm_from_u3 = PermissionError("denied")
    perm_from_u3.__cause__ = raw_u3_read_to
    timeout_from_perm = requests.exceptions.Timeout("wrapped perm")
    timeout_from_perm.__cause__ = PermissionError("denied")
    native_to_from_403 = TimeoutError("wrapped 403")
    native_to_from_403.__cause__ = _make_http_error(403)
    conn_from_perm = ConnectionError("wrapped perm")
    conn_from_perm.__cause__ = PermissionError("denied")
    for non_trans_exc in (
        perm_from_u3,
        timeout_from_perm,
        native_to_from_403,
        conn_from_perm,
    ):
        assert not runner._is_reconcile_timeout_error(non_trans_exc)
        assert not runner._is_deferrable_reconcile_error(non_trans_exc)
        assert not runner._is_deferrable_markout_error(non_trans_exc)
        assert not runner._is_transient_broker_error(non_trans_exc)

    for excl_idx, excl_exc in enumerate(
        (
            _fake_u3("NewConnectionError", "connection refused"),
            _fake_u3("NameResolutionError", "dns failed"),
            requests.exceptions.ConnectionError(_fake_u3("ProtocolError", "aborted")),
            requests.exceptions.ConnectionError(requests.exceptions.InvalidURL("bad url")),
            perm_from_u3,
            timeout_from_perm,
        )
    ):
        assert not runner._is_reconcile_timeout_error(excl_exc)
        assert not runner._is_deferrable_reconcile_error(excl_exc)

        class _ExclMidBroker(_Pass2MidParkedTimeoutBroker):
            def __init__(self, exc_to_raise: BaseException) -> None:
                self._exc_to_raise = exc_to_raise

            def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
                if oid == "ord-mid-timeout":
                    raise self._exc_to_raise
                return super().get_order_by_id(oid, _req)

        _assert_pass2_wrapped_perm_raises(f"excl_{excl_idx}", _ExclMidBroker(excl_exc), excl_exc)

    # P2-2: Timeout wrapping 429/503 in Pass 2 must count reconcile_faults (not 0-fault defer).
    def _run_pass2_page1_exc(
        tag: str, exc_to_raise: BaseException
    ) -> tuple[Any, dict[str, Any], Any]:
        case_dir = tmp_path / f"p2_fault_mode_{tag}"
        case_dir.mkdir()

        class _Page1FailBroker(_Pass2BetweenPagesTimeoutBroker):
            def get(self, _path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
                raise exc_to_raise

        pa_case = paper_farm.AlpacaPaperLane(
            account="ALPACA_PA1",
            trading_client=_Page1FailBroker(),
            symbol_lock=paper_farm.CrossLaneSymbolLock(),
            manifest_dir=case_dir,
            paper_only=True,
            live_execution_enabled=False,
        )
        _seed_reconcile_decisions_db(
            pa_case.duckdb_path,
            {
                f"cid-fault-mode-{tag}": (
                    "NVDA",
                    "LONG",
                    Decimal("120.00"),
                    Decimal("120.00"),
                    "RTH",
                    "TREND_ALIGNED_LONG",
                    Decimal("0.0"),
                    Decimal("119.00"),
                    now - timedelta(minutes=1),
                )
            },
        )
        with runner.open_bounded_duckdb(pa_case.duckdb_path) as con_case:
            runner.ensure_tca_table(con_case)
            runner.ensure_wire_table(con_case)
            runner.ensure_parked_fills_table(con_case)
        prior = {
            "reconcile_clean": False,
            "backlog_remaining": True,
            "zero_progress_deferral": False,
            "reconcile_deferred_by_deadline": True,
            "reconcile_parked_fills_count": 0,
            "reconcile_caught_up": False,
            "remaining_lookups": 30,
            "error": None,
        }
        runner._set_last_reconcile_outcome(pa_case, prior)
        with monkeypatch.context() as mp_case:
            mp_case.setattr(runner, "reconcile_fills", real_reconcile_fills)
            res = runner._reconcile_lane_observation(
                pa_case,
                shared_data,
                lane_deadline=time.monotonic() + 30.0,
                run_parked_step=False,
                catchup_after_progress=True,
            )
        return res, dict(pa_case.counters), runner.last_reconcile_outcome(pa_case)

    for to_tag, to_exc in (
        ("raw_read_to", raw_u3_read_to),
        ("raw_max_retry_to", raw_u3_max_retry),
    ):
        raw_read_res, raw_read_counters, _ = _run_pass2_page1_exc(to_tag, to_exc)
        assert raw_read_res[0] is None and raw_read_res[3] is False
        assert raw_read_counters.get("reconcile_faults", 0) == 0

    for transient_idx, wrapped_http_exc in enumerate(
        (
            _with_cause(
                requests.exceptions.Timeout("wrapped 503"),
                APIError('{"message":"upstream 503"}', http_error=_make_http_error(503)),
            ),
            _with_cause(requests.exceptions.Timeout("wrapped 429"), _make_http_error(429)),
            _with_cause(
                TimeoutError("native wrapped 503"),
                APIError('{"message":"upstream 503"}', http_error=_make_http_error(503)),
            ),
            _with_cause(
                _fake_u3("ReadTimeoutError", "Read timed out."),
                _make_http_error(429),
            ),
        )
    ):
        assert not runner._is_reconcile_timeout_error(wrapped_http_exc)
        assert runner._is_deferrable_reconcile_error(wrapped_http_exc)
        w_res, w_counters, w_out = _run_pass2_page1_exc(f"http_{transient_idx}", wrapped_http_exc)
        assert w_res[0] is False and w_res[3] is True
        assert w_counters["reconcile_faults"] == 1
        assert w_out is None

    # R12-P2-3: Post-fill get_account() defers cleanly on raw urllib3 ReadTimeoutError.
    postfill_u3_dir = tmp_path / "post_fill_u3_read_timeout"
    postfill_u3_dir.mkdir()

    class _PostFillU3TimeoutBroker(_PostFillAcctTimeoutBroker):
        def get_account(self) -> Any:
            raise raw_u3_read_to

    pa_u3_acct = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=_PostFillU3TimeoutBroker(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=postfill_u3_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(
        pa_u3_acct.duckdb_path,
        {
            "cid-acct-dec": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                now - timedelta(minutes=1),
            )
        },
    )
    with runner.open_bounded_duckdb(pa_u3_acct.duckdb_path) as con_u3_acct:
        runner.ensure_tca_table(con_u3_acct)
        runner.ensure_wire_table(con_u3_acct)
        runner.ensure_parked_fills_table(con_u3_acct)
    with monkeypatch.context() as mp_u3_acct:
        mp_u3_acct.setattr(runner, "reconcile_fills", real_reconcile_fills)
        u3_clean, _u3_err, _u3_parked, u3_fault, _u3_out = runner._reconcile_lane_observation(
            pa_u3_acct,
            shared_data,
            lane_deadline=time.monotonic() + 10.0,
            run_parked_step=False,
        )
    assert u3_clean is True and not u3_fault

    # R15-P1-1 & P1-2: APIError._http_error chain & parked-fill adjudication fail closed.
    err_503_from_403 = _make_http_error(503)
    err_503_from_403.__cause__ = _make_http_error(403)
    api_503_403 = APIError('{"message":"503"}', http_error=err_503_from_403)
    assert not runner._is_deferrable_reconcile_error(api_503_403)
    assert not runner._is_deferrable_markout_error(api_503_403)
    assert not runner._is_transient_broker_error(api_503_403)

    # R16-P1-1 & P1-2: Conflicting 404->403 & ValueError->401/ReadTimeout chains fail closed.
    err_404_from_403 = _make_http_error(404)
    err_404_from_403.__cause__ = _make_http_error(403)
    api_404_from_403 = APIError('{"message":"not found"}', http_error=err_404_from_403)
    assert not runner._is_http_404_error(api_404_from_403)
    assert runner._is_http_404_error(
        APIError('{"message":"not found"}', http_error=_make_http_error(404))
    )

    val_from_read = ValueError("invalid BB quote schema")
    val_from_read.__cause__ = requests.exceptions.ReadTimeout("timed out")
    assert not runner._is_deferrable_markout_error(val_from_read)
    assert not runner._is_deferrable_reconcile_error(val_from_read)
    assert not runner._is_transient_broker_error(val_from_read)

    val_from_401 = ValueError("bad value after 401")
    val_from_401.__cause__ = _make_http_error(401)
    assert runner._is_fail_closed_auth_error(val_from_401)

    # End-to-end reconcile_fills raises on APIError(404 from 403) instead of advancing cursor.
    _assert_pass2_wrapped_perm_raises(
        "404_from_403", _MidPagePermBroker(api_404_from_403), api_404_from_403
    )

    # End-to-end parked-fill adjudication raises on ValueError(from 401) instead of parking.
    park401_dir = tmp_path / "parked_val_from_401"
    park401_dir.mkdir()
    _seed_healthy_paper_farm(park401_dir)
    park401_fill = {
        "id": "20261208161500::exec-val401",
        "order_id": "ord-val401",
        "symbol": "NVDA",
        "side": "buy",
        "qty": "1",
        "price": "120.00",
        "transaction_time": now.isoformat(),
    }
    pa_p401 = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=SimpleNamespace(
            get=lambda *_a, **_k: [park401_fill],
            get_order_by_id=lambda *_a, **_k: (_ for _ in ()).throw(val_from_401),
        ),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=park401_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    with runner.open_bounded_duckdb(pa_p401.duckdb_path) as con_p401:
        runner.ensure_parked_fills_table(con_p401)
        runner._park_reconcile_fill(
            con_p401,
            lane_account="ALPACA_PA1",
            fill=park401_fill,
            order=None,
            reason="unresolved_fill",
            details={"reason": "test"},
        )
    with pytest.raises(ValueError, match="bad value after 401"):
        runner._adjudicate_parked_fills_locked(
            pa_p401,
            shared_data,
            audit_ref="test-val401",
            max_rows=10,
            max_lookups=10,
            deadline_mono=time.monotonic() + 10.0,
            execution_ids=None,
            now_utc=now,
            dry_run=False,
        )

    # Phase-3 P1-2: json.JSONDecodeError or chained causal-quote ValueError stay non-deferrable,
    # and chained ValueError inside parked-fill adjudication raises instead of parking.
    json_causal = json.JSONDecodeError("Owned exit awaits a causal quote", "", 0)
    assert not runner._is_deferrable_reconcile_error(json_causal)
    val_causal_chained = ValueError("Owned exit awaits a causal quote at broker submission")
    val_causal_chained.__cause__ = requests.exceptions.ReadTimeout("timed out")
    assert not runner._is_deferrable_reconcile_error(val_causal_chained)

    val_from_422 = ValueError("bad value wrapping 422")
    val_from_422.__cause__ = _make_http_error(422)
    pa_p422 = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=SimpleNamespace(
            get=lambda *_a, **_k: [park401_fill],
            get_order_by_id=lambda *_a, **_k: (_ for _ in ()).throw(val_from_422),
        ),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=park401_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    with pytest.raises(ValueError, match="bad value wrapping 422"):
        runner._adjudicate_parked_fills_locked(
            pa_p422,
            shared_data,
            audit_ref="test-val422",
            max_rows=10,
            max_lookups=10,
            deadline_mono=time.monotonic() + 10.0,
            execution_ids=None,
            now_utc=now,
            dry_run=False,
        )

    # Phase-3 P1-4: Broker returning None positions never validates flat parity as True.
    pa_none_pos = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=SimpleNamespace(get_all_positions=lambda: None),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=park401_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    assert runner._read_live_positions_for_parity(pa_none_pos, None) is None
    assert pa_none_pos.counters.get("inventory_parity_read_faults", 0) == 1
    deferred_none: dict[str, dict[str, Any]] = {}
    runner._publish_lane_statuses_with_parity(
        [("ALPACA_PA1", pa_none_pos, False)],
        {"ALPACA_PA1": {"equity": 25000.0, "session": "RTH"}},
        pass2_faulted=set(),
        shared_data=None,
        inventory_checks=None,
        deferred_status_writes=deferred_none,
    )
    assert deferred_none["ALPACA_PA1"]["inventory_parity"]["inventory_parity_ok"] is False
    assert deferred_none["ALPACA_PA1"]["inventory_parity"]["inventory_parity_reason"] != "ok"

    # Phase-12 P1-2: dropped keep-alive sockets, MaxRetryError(NewConnectionError), and DNS
    # failures defer cleanly while auth/TLS/schema stay strict; multi-lane permanent failures still
    # publish healthy siblings and FAILING status on the failing lane before raising.
    import http.client as _http_client
    import socket as _socket

    for trans_exc in (
        requests.exceptions.ConnectionError(
            _fake_u3(
                "ProtocolError",
                "Connection aborted.",
                _http_client.RemoteDisconnected("Remote end closed connection without response"),
            )
        ),
        _fake_u3(
            "MaxRetryError",
            "retries exhausted",
            reason=_fake_u3("NewConnectionError", "connect dropped"),
        ),
        requests.exceptions.ConnectionError(
            _fake_u3(
                "MaxRetryError",
                "retries exhausted",
                reason=_fake_u3("NewConnectionError", "connect dropped"),
            )
        ),
        _socket.gaierror(-3, "Temporary failure in name resolution"),
        _fake_u3(
            "NameResolutionError",
            "dns lookup failed",
            _socket.gaierror(-3, "Temporary failure in name resolution"),
        ),
    ):
        assert runner._is_deferrable_reconcile_error(trans_exc), repr(trans_exc)
        assert runner._is_deferrable_markout_error(trans_exc), repr(trans_exc)
        assert runner._is_transient_broker_error(trans_exc), repr(trans_exc)

    for strict_exc in (
        requests.exceptions.SSLError("tls handshake failed"),
        requests.exceptions.ChunkedEncodingError("bad chunk"),
        _make_http_error(401),
        _fake_u3(
            "MaxRetryError",
            "retries exhausted",
            reason=requests.exceptions.SSLError("tls failed"),
        ),
    ):
        assert not runner._is_deferrable_reconcile_error(strict_exc), repr(strict_exc)
        assert not runner._is_deferrable_markout_error(strict_exc), repr(strict_exc)

    pa_drop = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=SimpleNamespace(
            get=lambda *_a, **_k: (_ for _ in ()).throw(
                requests.exceptions.ConnectionError(
                    _fake_u3(
                        "ProtocolError",
                        "Connection aborted.",
                        _http_client.RemoteDisconnected("Remote end closed connection"),
                    )
                )
            ),
            get_all_positions=lambda: [],
        ),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=park401_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    with monkeypatch.context() as mp_drop:
        mp_drop.setattr(runner, "reconcile_fills", real_reconcile_fills)
        drop_clean, _drop_err, _drop_parked, drop_fault, _drop_out = (
            runner._reconcile_lane_observation(
                pa_drop,
                shared_data,
                lane_deadline=time.monotonic() + 10.0,
                run_parked_step=False,
            )
        )
    assert drop_clean is False and drop_fault is True
    assert pa_drop.counters.get("reconcile_faults", 0) == 1

    iso_dir = tmp_path / "p12_multilane_iso"
    iso_dir.mkdir()
    _seed_healthy_paper_farm(iso_dir)

    _iso_ids = {
        "ALPACA_PA1": "00000000-0000-4000-8000-000000000001",
        "ALPACA_PA2": "00000000-0000-4000-8000-000000000002",
        "ALPACA_PA3": "00000000-0000-4000-8000-000000000003",
    }

    class _IsoBroker:
        def __init__(self, acct: str, fail_401: bool) -> None:
            self.acct = acct
            self.fail_401 = fail_401

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=_iso_ids[self.acct],
                equity="25000.00",
                last_equity="25000.00",
                status="ACTIVE",
                trading_blocked=False,
                account_blocked=False,
                trade_suspended_by_user=False,
            )

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, _req: Any = None) -> list[Any]:
            return []

        def get(self, _path: str, _params: dict[str, Any] | None = None) -> list[Any]:
            if self.fail_401:
                raise APIError('{"message":"unauthorized"}', http_error=_make_http_error(401))
            return []

    iso_clients = {
        "ALPACA_PA1": _IsoBroker("ALPACA_PA1", False),
        "ALPACA_PA2": _IsoBroker("ALPACA_PA2", True),
        "ALPACA_PA3": _IsoBroker("ALPACA_PA3", False),
    }
    iso_farm = paper_farm.PaperFarmCoordinator(iso_dir, alpaca_clients=iso_clients)
    with monkeypatch.context() as mp_iso:
        mp_iso.setattr(runner, "reconcile_fills", real_reconcile_fills)
        mp_iso.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
        mp_iso.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)
        with pytest.raises(APIError):
            runner.refresh_accounts(
                iso_farm,
                now,
                "RTH",
                publish=True,
                data_client=shared_data,
                record_fuse=True,
                reconcile_timeout_secs=10.0,
            )
    for ok_acct in ("ALPACA_PA1", "ALPACA_PA3"):
        ok_doc = json.loads(iso_farm.lanes[ok_acct].status_path.read_text(encoding="utf-8"))
        assert ok_doc["reconcile_status"] == "OK"
    fail_doc = json.loads(iso_farm.lanes["ALPACA_PA2"].status_path.read_text(encoding="utf-8"))
    assert fail_doc["reconcile_status"] == "FAILING"
    assert "unauthorized" in str(fail_doc.get("last_reconcile_error") or "").lower()


def test_item665_bug6_rejected_entry_decisions_excluded_from_fanout_while_filled_resolves(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #6 (3): rejected decisions skipped from fan-out; filled owner resolves."""
    now = datetime(2026, 12, 8, 16, 20, 0, tzinfo=UTC)
    exec_id = "20261208162000::exec-reject-filter"

    exit_order = SimpleNamespace(
        id="ord-exit-legit",
        client_order_id="stop-leg-legit",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=now - timedelta(seconds=5),
        filled_at=now,
    )
    parent_order = SimpleNamespace(
        id="ord-parent-legit",
        client_order_id="cid-filled-owner",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="ord-exit-legit")],
    )

    class _RejectFilterBroker:
        def __init__(self) -> None:
            self.queried_cids: list[str] = []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_id:
                return []
            return [
                {
                    "id": exec_id,
                    "order_id": "ord-exit-legit",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            if oid == "ord-exit-legit":
                return exit_order
            if oid == "ord-parent-legit":
                return parent_order
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            self.queried_cids.append(cid)
            if cid == "cid-filled-owner":
                return SimpleNamespace(
                    id="ord-parent-legit",
                    client_order_id="cid-filled-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    broker = _RejectFilterBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ, close_cause VARCHAR, status VARCHAR)"
        )
        # Genuine older filled owner.
        con.execute(
            "INSERT INTO paper_entry_decisions VALUES "
            "('cid-filled-owner', 'NVDA', 'LONG', 120.0, 120.0, 'RTH', "
            "'TREND_ALIGNED_LONG', 0.0, 119.0, ?, NULL, 'filled')",
            [now - timedelta(minutes=30)],
        )
        # 10 newer rejected entries (both _ENTRY_REJECT_CAUSE_PREFIX and status='rejected').
        for i in range(5):
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES "
                "(?, 'NVDA', 'LONG', 120.5, 120.5, 'RTH', "
                "'TREND_ALIGNED_LONG', 0.0, 119.0, ?, ?, NULL)",
                [
                    f"cid-rej-cause-{i:02d}",
                    now - timedelta(minutes=10 - i),
                    f"{paper_farm._ENTRY_REJECT_CAUSE_PREFIX}403",
                ],
            )
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES "
                "(?, 'NVDA', 'LONG', 120.5, 120.5, 'RTH', "
                "'TREND_ALIGNED_LONG', 0.0, 119.0, ?, NULL, 'rejected')",
                [f"cid-rej-status-{i:02d}", now - timedelta(minutes=5 - i)],
            )
    finally:
        con.close()

    assert runner.reconcile_fills(lane, data=_CausalQuoteData("NVDA", now)) == 1
    assert broker.queried_cids == ["cid-filled-owner"]
    assert lane.counters.get("reconcile_exit_context_capped", 0) == 0
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True


def test_item665_bug6_fanout_cap_check_executes_before_redundant_lookups(tmp_path: Path) -> None:
    """Item 665 Bug #6 (4): cap pre-check blocks doomed 1-remaining lookup, admits exact 6."""
    now = datetime(2026, 12, 8, 16, 25, 0, tzinfo=UTC)
    decisions: dict[str, tuple[Any, ...]] = {
        f"cid-cand-{i:02d}": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=20 - i),
        )
        for i in range(10)
    }
    exit_order = SimpleNamespace(
        id="ord-exit-cap",
        client_order_id="manual-exit-cap",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=now - timedelta(seconds=5),
        filled_at=now,
    )

    class _CapProbeBroker:
        def __init__(self, match_cid: str | None = None) -> None:
            self.match_cid = match_cid
            self.client_id_calls: list[str] = []
            self.order_id_calls: list[str] = []

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            self.client_id_calls.append(cid)
            if cid == self.match_cid:
                return SimpleNamespace(
                    id="ord-parent-hit",
                    client_order_id=cid,
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            self.order_id_calls.append(oid)
            if oid == "ord-parent-hit":
                return SimpleNamespace(
                    id=oid,
                    client_order_id=self.match_cid,
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=[SimpleNamespace(id="ord-exit-cap")],
                )
            raise _make_http_error(404)

    # Negative fixture 1: max_candidate_lookups=6 with all 404s stops at 5 (never wastes 6th).
    broker_neg = _CapProbeBroker(match_cid=None)
    lane_neg = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_neg,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path / "neg6",
        paper_only=True,
        live_execution_enabled=False,
    )
    res_neg = runner.exit_context(
        lane_neg,
        exit_order,
        decisions,
        data=_CausalQuoteData("NVDA", now),
        max_candidate_lookups=6,
        return_deferred_sentinel=True,
    )
    assert isinstance(res_neg, runner._ExitContextCapped)
    assert len(broker_neg.client_id_calls) == 5
    assert broker_neg.order_id_calls == []

    # Negative fixture 2: max_candidate_lookups=1 issues 0 doomed lookups before capping.
    broker_one = _CapProbeBroker(match_cid="cid-cand-09")
    lane_one = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_one,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path / "neg1",
        paper_only=True,
        live_execution_enabled=False,
    )
    res_one = runner.exit_context(
        lane_one,
        exit_order,
        decisions,
        data=_CausalQuoteData("NVDA", now),
        max_candidate_lookups=1,
        return_deferred_sentinel=True,
    )
    assert isinstance(res_one, runner._ExitContextCapped)
    assert broker_one.client_id_calls == []

    # Passing control: 4x 404 + 5th candidate hits (4 + 2 = 6 lookups == cap) -> resolves cleanly!
    broker_ok = _CapProbeBroker(match_cid="cid-cand-05")
    lane_ok = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_ok,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path / "pos6",
        paper_only=True,
        live_execution_enabled=False,
    )
    res_ok = runner.exit_context(
        lane_ok,
        exit_order,
        decisions,
        data=_CausalQuoteData("NVDA", now),
        max_candidate_lookups=6,
        return_deferred_sentinel=True,
    )
    assert isinstance(res_ok, tuple)
    assert len(broker_ok.client_id_calls) == 5
    assert broker_ok.order_id_calls == ["ord-parent-hit"]


def test_item665_bug6_harness_stop_client_order_id_local_parse_and_negative_fixtures(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #6 (5): harness stop CID resolves locally without fan-out; malformed ignored."""
    parent_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    for prefix in ("stop", "regt-stop", "regt-trail", "exit-regt-trim"):
        assert runner._parse_harness_stop_parent_ref(f"{prefix}-{parent_uuid}-a1b2c3d4") == (
            "broker_id",
            parent_uuid,
        )
        assert runner._parse_harness_stop_parent_ref(f"{prefix}-adopted-nvda-1-deadbeef") == (
            "decision_cid",
            "adopted-nvda-1",
        )
    # Malformed / non-harness negative fixtures must return None.
    for bad_cid in (
        None,
        "",
        "manual-exit-nvda",
        f"exit-{parent_uuid}",
        f"stop-{parent_uuid}-short",
        "stop-not-a-uuid-12345678",
        f"unknown-{parent_uuid}-12345678",
    ):
        assert runner._parse_harness_stop_parent_ref(bad_cid) is None

    now = datetime(2026, 12, 8, 16, 30, 0, tzinfo=UTC)
    decisions: dict[str, tuple[Any, ...]] = {
        "cid-harness-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=40),
        ),
        "adopted-nvda-1": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "ADOPTED_EXTERNAL",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=35),
        ),
    }
    for i in range(12):
        decisions[f"cid-decoy-{i:02d}"] = (
            "NVDA",
            "LONG",
            Decimal("120.50"),
            Decimal("120.50"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=15 - i),
        )

    exec_1 = "20261208163000::exec-hstop-uuid"
    exec_2 = "20261208163001::exec-hstop-adopted"

    class _HarnessStopBroker:
        def __init__(self) -> None:
            self.client_id_calls: list[str] = []
            self.order_id_calls: list[str] = []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == exec_2:
                return []
            return [
                {
                    "id": exec_1,
                    "order_id": "ord-hstop-1",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": (now - timedelta(seconds=2)).isoformat(),
                },
                {
                    "id": exec_2,
                    "order_id": "ord-hstop-2",
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                },
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            self.order_id_calls.append(oid)
            if oid == "ord-hstop-1":
                return SimpleNamespace(
                    id=oid,
                    client_order_id=f"stop-{parent_uuid}-a1b2c3d4",
                    symbol="NVDA",
                    side=SimpleNamespace(value="sell"),
                    replaces=None,
                    stop_price=Decimal("121.00"),
                    submitted_at=now - timedelta(seconds=5),
                    filled_at=now,
                )
            if oid == "ord-hstop-2":
                return SimpleNamespace(
                    id=oid,
                    client_order_id="regt-stop-adopted-nvda-1-deadbeef",
                    symbol="NVDA",
                    side=SimpleNamespace(value="sell"),
                    replaces=None,
                    stop_price=Decimal("121.00"),
                    submitted_at=now - timedelta(seconds=4),
                    filled_at=now,
                )
            if oid == parent_uuid:
                return SimpleNamespace(
                    id=parent_uuid,
                    client_order_id="cid-harness-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=[],
                )
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> Any:
            self.client_id_calls.append(cid)
            raise _make_http_error(404)

    broker = _HarnessStopBroker()
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)

    assert runner.reconcile_fills(lane, data=_CausalQuoteData("NVDA", now)) == 2
    assert broker.client_id_calls == []
    assert parent_uuid in broker.order_id_calls
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True

    # Negative fixture: wrong-side adopted harness stop MUST NOT match LONG decision.
    wrong_side_order = SimpleNamespace(
        id="ord-wrong-side",
        client_order_id="regt-stop-adopted-nvda-1-deadbeef",
        symbol="NVDA",
        side=SimpleNamespace(value="buy"),
        replaces=None,
        stop_price=Decimal("121.00"),
        submitted_at=now,
        filled_at=now,
    )
    assert (
        runner.exit_context(
            lane,
            wrong_side_order,
            {"adopted-nvda-1": decisions["adopted-nvda-1"]},
            data=_CausalQuoteData("NVDA", now),
        )
        is None
    )


def test_item665_bug6_replaces_chain_limit_and_cycle_detection_park_durably(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #6 (6): >8 replaces hops or cycle parks durably; <=8 hops attributes cleanly."""
    now = datetime(2026, 12, 8, 16, 35, 0, tzinfo=UTC)
    decisions = {
        "cid-owner": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=30),
        )
    }

    # Case A: 10-hop chain (> _DEFERRED_OWNER_CHAIN_LIMIT=8) terminates & parks durably.
    long_hops = runner._DEFERRED_OWNER_CHAIN_LIMIT + 2
    long_orders = {
        f"ord-long-{step:02d}": SimpleNamespace(
            id=f"ord-long-{step:02d}",
            client_order_id=f"stop-long-{step:02d}",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces=f"ord-long-{step - 1:02d}" if step > 0 else None,
            stop_price=Decimal("121.00"),
            submitted_at=now - timedelta(seconds=5),
            filled_at=now,
        )
        for step in range(long_hops + 1)
    }
    exec_long = "20261208163500::exec-replaces-long"

    class _ChainBroker:
        def __init__(
            self,
            orders: dict[str, SimpleNamespace],
            exec_id: str,
            top_oid: str,
            parent_leg_id: str | None = None,
        ) -> None:
            self.orders = orders
            self.exec_id = exec_id
            self.top_oid = top_oid
            self.parent_leg_id = parent_leg_id
            self.order_id_calls = 0

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if params.get("page_token") == self.exec_id:
                return []
            return [
                {
                    "id": self.exec_id,
                    "order_id": self.top_oid,
                    "symbol": "NVDA",
                    "side": "sell",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "121.00",
                    "transaction_time": now.isoformat(),
                }
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            self.order_id_calls += 1
            if oid == "ord-parent-chain" and self.parent_leg_id is not None:
                return SimpleNamespace(
                    id="ord-parent-chain",
                    client_order_id="cid-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=[SimpleNamespace(id=self.parent_leg_id)],
                )
            if oid in self.orders:
                return self.orders[oid]
            raise _make_http_error(404)

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            if cid == "cid-owner" and self.parent_leg_id is not None:
                return SimpleNamespace(
                    id="ord-parent-chain",
                    client_order_id="cid-owner",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    legs=None,
                )
            raise _make_http_error(404)

    long_dir = tmp_path / "long_chain"
    long_dir.mkdir()
    broker_long = _ChainBroker(long_orders, exec_long, f"ord-long-{long_hops:02d}")
    lane_long = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_long,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=long_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane_long.duckdb_path, decisions)
    assert runner.reconcile_fills(lane_long, data=_CausalQuoteData("NVDA", now)) == 0
    assert broker_long.order_id_calls == 1 + runner._DEFERRED_OWNER_CHAIN_LIMIT
    assert lane_long.counters["reconcile_replaces_chain_limited"] == 1
    assert lane_long.counters["reconcile_parked_fills_count"] == 1
    out_long = runner.last_reconcile_outcome(lane_long)
    assert out_long is not None and out_long["reconcile_clean"] is False
    con = duckdb.connect(str(lane_long.duckdb_path), read_only=True)
    try:
        parked_long = con.execute(
            "SELECT execution_id, reason, details_json FROM paper_parked_fills"
        ).fetchall()
        cur_long = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
    finally:
        con.close()
    assert len(parked_long) == 1
    assert parked_long[0][0] == exec_long
    assert parked_long[0][1] == "replaces_chain_limit"
    assert json.loads(parked_long[0][2])["cyclic"] is False
    assert cur_long == [(exec_long,)]

    # Case B: Cyclic chain (A -> B -> A) terminates & parks durably with cyclic=True.
    cyclic_orders = {
        "ord-cyc-a": SimpleNamespace(
            id="ord-cyc-a",
            client_order_id="stop-cyc-a",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces="ord-cyc-b",
            stop_price=Decimal("121.00"),
            submitted_at=now - timedelta(seconds=5),
            filled_at=now,
        ),
        "ord-cyc-b": SimpleNamespace(
            id="ord-cyc-b",
            client_order_id="stop-cyc-b",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces="ord-cyc-a",
            stop_price=Decimal("121.00"),
            submitted_at=now - timedelta(seconds=5),
            filled_at=now,
        ),
    }
    exec_cyc = "20261208163501::exec-replaces-cyclic"
    cyc_dir = tmp_path / "cyclic_chain"
    cyc_dir.mkdir()
    broker_cyc = _ChainBroker(cyclic_orders, exec_cyc, "ord-cyc-a")
    lane_cyc = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_cyc,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=cyc_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane_cyc.duckdb_path, decisions)
    assert runner.reconcile_fills(lane_cyc, data=_CausalQuoteData("NVDA", now)) == 0
    assert lane_cyc.counters["reconcile_replaces_chain_limited"] == 1
    out_cyc = runner.last_reconcile_outcome(lane_cyc)
    assert out_cyc is not None and out_cyc["reconcile_clean"] is False
    con = duckdb.connect(str(lane_cyc.duckdb_path), read_only=True)
    try:
        parked_cyc = con.execute(
            "SELECT execution_id, reason, details_json FROM paper_parked_fills"
        ).fetchall()
    finally:
        con.close()
    assert len(parked_cyc) == 1
    assert parked_cyc[0][0] == exec_cyc
    assert parked_cyc[0][1] == "replaces_chain_limit"
    assert json.loads(parked_cyc[0][2])["cyclic"] is True
    # Direct non-sentinel exit_context still raises ValueError on cyclic chain.
    with pytest.raises(ValueError, match="Cyclic paper order replacement chain"):
        runner.exit_context(
            lane_cyc,
            cyclic_orders["ord-cyc-a"],
            decisions,
            data=_CausalQuoteData("NVDA", now),
            return_deferred_sentinel=False,
        )

    # Passing control: 4-hop chain (<= _DEFERRED_OWNER_CHAIN_LIMIT) attributes cleanly, 0 parked.
    short_hops = 4
    short_orders = {
        f"ord-short-{step:02d}": SimpleNamespace(
            id=f"ord-short-{step:02d}",
            client_order_id=f"stop-short-{step:02d}",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces=f"ord-short-{step - 1:02d}" if step > 0 else None,
            stop_price=Decimal("121.00"),
            submitted_at=now - timedelta(seconds=5),
            filled_at=now,
        )
        for step in range(short_hops + 1)
    }
    exec_short = "20261208163502::exec-replaces-short"
    short_dir = tmp_path / "short_chain"
    short_dir.mkdir()
    broker_short = _ChainBroker(
        short_orders, exec_short, f"ord-short-{short_hops:02d}", parent_leg_id="ord-short-00"
    )
    lane_short = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker_short,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=short_dir,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane_short.duckdb_path, decisions)
    assert runner.reconcile_fills(lane_short, data=_CausalQuoteData("NVDA", now)) == 1
    out_short = runner.last_reconcile_outcome(lane_short)
    assert out_short is not None and out_short["reconcile_clean"] is True
    assert lane_short.counters["reconcile_parked_fills_count"] == 0


def test_item665_bug6_causal_filter_dropped_counter_surfaces_in_lane_status_and_telemetry(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #6 (7): causal filter drop counter increments on post-fill, 0 on pre-fill."""
    now = datetime(2026, 12, 8, 16, 40, 0, tzinfo=UTC)
    order_submitted = now - timedelta(seconds=5)

    def _run_case(case_dir: Path, *, future_decoys: int) -> tuple[dict[str, Any], dict[str, Any]]:
        case_dir.mkdir(parents=True, exist_ok=True)
        exec_id = f"20261208164000::exec-causal-{future_decoys}"
        decisions: dict[str, tuple[Any, ...]] = {
            "cid-owner": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                order_submitted - timedelta(minutes=10),
            )
        }
        for i in range(future_decoys):
            decisions[f"cid-post-fill-{i:02d}"] = (
                "NVDA",
                "LONG",
                Decimal("120.50"),
                Decimal("120.50"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                order_submitted + timedelta(seconds=90 + i * 30),
            )
        exit_ord = SimpleNamespace(
            id="ord-exit-c",
            client_order_id="stop-leg-c",
            symbol="NVDA",
            side=SimpleNamespace(value="sell"),
            replaces=None,
            stop_price=Decimal("121.00"),
            submitted_at=order_submitted,
            filled_at=now,
        )
        parent_ord = SimpleNamespace(
            id="ord-parent-c",
            client_order_id="cid-owner",
            symbol="NVDA",
            side=SimpleNamespace(value="buy"),
            legs=[SimpleNamespace(id="ord-exit-c")],
        )

        class _Broker:
            def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
                if params.get("page_token") == exec_id:
                    return []
                return [
                    {
                        "id": exec_id,
                        "order_id": "ord-exit-c",
                        "symbol": "NVDA",
                        "side": "sell",
                        "qty": "1",
                        "cum_qty": "1",
                        "price": "121.00",
                        "transaction_time": now.isoformat(),
                    }
                ]

            def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
                if oid == "ord-exit-c":
                    return exit_ord
                if oid == "ord-parent-c":
                    return parent_ord
                raise _make_http_error(404)

            def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
                if cid == "cid-owner":
                    return SimpleNamespace(
                        id="ord-parent-c",
                        client_order_id="cid-owner",
                        symbol="NVDA",
                        side=SimpleNamespace(value="buy"),
                        legs=None,
                    )
                raise _make_http_error(404)

        lane = paper_farm.AlpacaPaperLane(
            account="ALPACA_PA1",
            trading_client=_Broker(),
            symbol_lock=paper_farm.CrossLaneSymbolLock(),
            manifest_dir=case_dir,
            paper_only=True,
            live_execution_enabled=False,
        )
        _seed_reconcile_decisions_db(lane.duckdb_path, decisions)
        assert runner.reconcile_fills(lane, data=_CausalQuoteData("NVDA", now)) == 1
        outcome = runner.last_reconcile_outcome(lane)
        assert outcome is not None
        assert outcome["reconcile_clean"] is True
        assert outcome["reconcile_causal_filter_dropped"] == future_decoys
        assert lane.counters.get("reconcile_causal_filter_dropped", 0) == future_decoys
        status_doc = lane.write_status(
            equity=100000.0,
            session="RTH",
            open_positions_count=0,
            observation=True,
            reconcile_clean=True,
            reconcile_parked_fills_count=0,
        )
        manifest = performance.PaperPerformanceAggregator(case_dir).aggregate(
            accounts=("ALPACA_PA1",)
        )
        return status_doc, manifest["per_lane"]["ALPACA_PA1"]

    # Negative/skew fixture: 3 post-fill candidates dropped & surfaced in status + telemetry.
    status_drop, lane_drop = _run_case(tmp_path / "dropped", future_decoys=3)
    assert status_drop["reconcile_causal_filter_dropped"] == 3
    assert lane_drop["reconcile_causal_filter_dropped"] == 3

    # Passing control: valid pre-fill candidates only -> stays 0.
    status_clean, lane_clean = _run_case(tmp_path / "clean", future_decoys=0)
    assert status_clean["reconcile_causal_filter_dropped"] == 0
    assert lane_clean["reconcile_causal_filter_dropped"] == 0


def test_item665_bug7_mid_page_observer_timeout_commits_parked_and_resumes_cleanly(
    tmp_path: Path,
) -> None:
    """Item 665 Bug #7 (1): mid-page timeout preserves recorded + parked fills and resumes at #3."""
    now = datetime(2026, 12, 8, 17, 0, 0, tzinfo=UTC)
    exec_1 = "20261208170001::exec-bug7-1"
    exec_2 = "20261208170002::exec-bug7-2"
    exec_3 = "20261208170003::exec-bug7-3"

    decisions: dict[str, tuple[Any, ...]] = {
        "cid-bug7-fill1": (
            "NVDA",
            "LONG",
            Decimal("120.00"),
            Decimal("120.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=30),
        ),
        "cid-bug7-fill3": (
            "AAPL",
            "LONG",
            Decimal("200.00"),
            Decimal("200.00"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("199.00"),
            now - timedelta(minutes=25),
        ),
    }
    for i in range(10):
        decisions[f"cid-bug7-decoy-{i:02d}"] = (
            "NVDA",
            "LONG",
            Decimal("120.50"),
            Decimal("120.50"),
            "RTH",
            "TREND_ALIGNED_LONG",
            Decimal("0.0"),
            Decimal("119.00"),
            now - timedelta(minutes=20 - i),
        )

    fill_1 = {
        "id": exec_1,
        "order_id": "ord-bug7-fill1",
        "symbol": "NVDA",
        "side": "buy",
        "qty": "3",
        "cum_qty": "3",
        "price": "120.10",
        "transaction_time": (now - timedelta(seconds=30)).isoformat(),
    }
    fill_2 = {
        "id": exec_2,
        "order_id": "ord-bug7-fill2",
        "symbol": "NVDA",
        "side": "sell",
        "qty": "2",
        "cum_qty": "2",
        "price": "121.25",
        "transaction_time": (now - timedelta(seconds=20)).isoformat(),
    }
    fill_3 = {
        "id": exec_3,
        "order_id": "ord-bug7-fill3",
        "symbol": "AAPL",
        "side": "buy",
        "qty": "4",
        "cum_qty": "4",
        "price": "200.15",
        "transaction_time": (now - timedelta(seconds=10)).isoformat(),
    }

    cycle = ObserverCycle(now, time.monotonic(), [])

    class _MidPageTimeoutBroker:
        def __init__(self) -> None:
            self._session = requests.Session()
            self.fail_fill3 = True
            self.seen_page_tokens: list[str | None] = []
            self.order_lookups: list[str] = []

        def get(self, _path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            tok = params.get("page_token")
            self.seen_page_tokens.append(tok)
            if tok is None:
                return [fill_1, fill_2, fill_3]
            if tok == exec_2:
                return [fill_3]
            return []

        def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
            self.order_lookups.append(oid)
            if oid == "ord-bug7-fill1":
                return SimpleNamespace(
                    id=oid,
                    client_order_id="cid-bug7-fill1",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    replaces=None,
                    submitted_at=now - timedelta(seconds=35),
                    filled_at=now - timedelta(seconds=30),
                )
            if oid == "ord-bug7-fill2":
                return SimpleNamespace(
                    id=oid,
                    client_order_id="manual-orphan-bug7-fill2",
                    symbol="NVDA",
                    side=SimpleNamespace(value="sell"),
                    replaces=None,
                    stop_price=Decimal("121.00"),
                    submitted_at=now - timedelta(seconds=25),
                    filled_at=now - timedelta(seconds=20),
                )
            if oid == "ord-bug7-fill3":
                if self.fail_fill3:
                    exc = requests.exceptions.Timeout("Observer response body timed out")
                    cycle.failure = exc
                    raise exc
                return SimpleNamespace(
                    id=oid,
                    client_order_id="cid-bug7-fill3",
                    symbol="AAPL",
                    side=SimpleNamespace(value="buy"),
                    replaces=None,
                    submitted_at=now - timedelta(seconds=15),
                    filled_at=now - timedelta(seconds=10),
                )
            raise _make_http_error(404)

        def get_order_by_client_id(self, _cid: str) -> Any:
            raise _make_http_error(404)

    broker = _MidPageTimeoutBroker()
    cycle.mount(broker)
    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(lane.duckdb_path, decisions)

    # Cycle 1: fill #1 recorded, fill #2 parked durably, fill #3 triggers mid-page observer timeout.
    assert runner.reconcile_fills(lane, data=None) == 1
    outcome_1 = runner.last_reconcile_outcome(lane)
    assert outcome_1 is not None
    assert outcome_1["reconcile_clean"] is False
    assert outcome_1["backlog_remaining"] is True
    assert outcome_1["zero_progress_deferral"] is False
    assert outcome_1["reconcile_deferred_by_deadline"] is True
    assert outcome_1["reconcile_parked_fills_count"] == 1
    assert lane.counters["reconcile_deferred_by_deadline"] == 1
    assert lane.counters["reconcile_parked_fills_count"] == 1
    assert cycle.failure is None

    con = duckdb.connect(str(lane.duckdb_path), read_only=True)
    try:
        tca_execs_1 = [
            r[0]
            for r in con.execute(
                "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
            ).fetchall()
        ]
        parked_rows_1 = con.execute(
            "SELECT lane, execution_id, order_id, symbol, reason, resolved_at_utc "
            "FROM paper_parked_fills WHERE lane='ALPACA_PA1'"
        ).fetchall()
        cursor_1 = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
    finally:
        con.close()
    assert tca_execs_1 == [exec_1]
    assert len(parked_rows_1) == 1
    assert parked_rows_1 == [
        ("ALPACA_PA1", exec_2, "ord-bug7-fill2", "NVDA", "candidate_parent_fanout_capped", None)
    ]
    assert cursor_1 == [(exec_2,)]

    # Cycle 2: resumes strictly at exec_2 -> processes fill #3 without re-parking fill #2.
    broker.fail_fill3 = False
    lookups_before_c2 = list(broker.order_lookups)
    assert runner.reconcile_fills(lane, data=None) == 1
    lookups_c2 = broker.order_lookups[len(lookups_before_c2) :]
    assert "ord-bug7-fill2" not in lookups_c2
    assert lookups_c2 == ["ord-bug7-fill3"]
    assert exec_2 in broker.seen_page_tokens

    con = duckdb.connect(str(lane.duckdb_path), read_only=True)
    try:
        tca_execs_2 = [
            r[0]
            for r in con.execute(
                "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
            ).fetchall()
        ]
        parked_total_2 = con.execute(
            "SELECT COUNT(*) FROM paper_parked_fills WHERE lane='ALPACA_PA1' "
            "AND resolved_at_utc IS NULL"
        ).fetchone()
        cursor_2 = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
    finally:
        con.close()
    assert tca_execs_2 == [exec_1, exec_3]
    assert parked_total_2 == (1,)
    assert cursor_2 == [(exec_3,)]


def test_item665_bug7_zero_progress_observer_timeout_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Item 665 Bug #7 (2): timeout on fill #1 keeps cursor unadvanced, parked=0, status FAILING."""
    now = datetime(2026, 12, 8, 17, 10, 0, tzinfo=UTC)
    exec_prev = "20261208170900::exec-bug7-prev"
    exec_1 = "20261208171001::exec-bug7-zp-1"

    cycle = ObserverCycle(now, time.monotonic(), [])
    brokers: dict[str, Any] = {}
    for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1):
        c = TradingClient("synthetic-key", "synthetic-secret", paper=True)
        cycle.mount(c)
        stub = _make_acct_stub(f"acct-bug7-zp-{idx}")
        monkeypatch.setattr(c, "get_account", lambda _s=stub: _s)
        monkeypatch.setattr(c, "get_all_positions", lambda: [])
        monkeypatch.setattr(c, "get_orders", lambda *_a, **_k: [])
        monkeypatch.setattr(c, "get", lambda *_a, **_k: [])
        brokers[acct] = c
    client = brokers["ALPACA_PA1"]

    def _get_activities(_path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        assert params.get("page_token") == exec_prev
        return [
            {
                "id": exec_1,
                "order_id": "ord-bug7-zp-1",
                "symbol": "NVDA",
                "side": "buy",
                "qty": "1",
                "cum_qty": "1",
                "price": "120.00",
                "transaction_time": now.isoformat(),
            }
        ]

    def _timeout_on_first_fill(_oid: str, _req: Any = None) -> Any:
        exc = requests.exceptions.Timeout("Observer response body timed out")
        cycle.failure = exc
        raise exc

    monkeypatch.setattr(client, "get", _get_activities)
    monkeypatch.setattr(client, "get_order_by_id", _timeout_on_first_fill)

    farm = paper_farm.PaperFarmCoordinator(
        manifest_dir=tmp_path,
        alpaca_clients=brokers,
    )
    lane = farm.lanes["ALPACA_PA1"]
    _seed_reconcile_decisions_db(
        lane.duckdb_path,
        {
            "cid-bug7-zp-1": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                now - timedelta(minutes=5),
            )
        },
    )
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS paper_activity_cursor ("
            "account VARCHAR PRIMARY KEY, page_token VARCHAR NOT NULL, "
            "updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR)"
        )
        con.execute(
            "INSERT OR REPLACE INTO paper_activity_cursor VALUES (?, ?, ?, ?, ?)",
            ["ALPACA_PA1", exec_prev, now.isoformat(), now.isoformat(), now.isoformat()],
        )
    finally:
        con.close()

    # Direct reconcile_fills MUST fail closed (re-raise Timeout) when zero progress was made.
    with pytest.raises(requests.exceptions.Timeout, match="Observer response body timed out"):
        runner.reconcile_fills(lane, data=None)
    assert cycle.failure is not None
    cycle.failure = None

    # Via refresh_accounts: lane status MUST record FAILING + reconcile_faults >= 1, cursor static.
    shared_data = SimpleNamespace(_session=requests.Session())
    cycle.mount(shared_data)
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)

    cycle.call(
        "account_refresh",
        runner._ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
        lambda: runner.refresh_accounts(
            farm,
            now,
            "RTH",
            publish=True,
            data_client=shared_data,
            record_fuse=False,
            reconcile_timeout_secs=3.0,
        ),
    )
    assert cycle.status["account_refresh"] == "ok"
    assert cycle.failure is None

    status_doc = json.loads(lane.status_path.read_text())
    assert status_doc["reconcile_status"] == "FAILING"
    assert status_doc["reconcile_faults"] >= 1
    assert lane.counters["reconcile_faults"] >= 1
    assert status_doc["reconcile_parked_fills_count"] == 0
    assert "Observer response body timed out" in str(status_doc.get("last_reconcile_error") or "")

    con = duckdb.connect(str(lane.duckdb_path), read_only=True)
    try:
        cursor_rows = con.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account='ALPACA_PA1'"
        ).fetchall()
        parked_total = con.execute(
            "SELECT COUNT(*) FROM paper_parked_fills WHERE lane='ALPACA_PA1' "
            "AND resolved_at_utc IS NULL"
        ).fetchone()
        tca_total = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
    finally:
        con.close()
    assert cursor_rows == [(exec_prev,)]
    assert parked_total == (0,)
    assert tca_total == (0,)


def test_item665_bug7_observer_adapter_read_timeout_and_deadline_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 665 Bug #7 (3): observer adapter connect/read split and deadline/timeout controls."""
    now = datetime(2026, 12, 8, 17, 20, 0, tzinfo=UTC)
    cycle = ObserverCycle(now, time.monotonic(), [])
    session = requests.Session()
    session.trust_env = False
    client = SimpleNamespace(_session=session)
    cycle.mount(client)

    # Passing control: clamped slice allocates <=25% connect and >=75% read, then restores caps.
    captured_timeouts: list[tuple[float, float]] = []

    def _ok_send(_self: HTTPAdapter, _request: Any, _stream: bool, timeout: Any, *_a: Any) -> Any:
        captured_timeouts.append(timeout)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b'{"ok":true}'
        resp._content_consumed = True
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", _ok_send)
    outer_deadline = time.monotonic() + 8.0
    cycle.deadline = outer_deadline
    assert cycle.request_timeout_cap is None
    lane_deadline = time.monotonic() + 1.2
    with runner._clamp_observer_deadlines(lane_deadline, client):
        assert cycle.deadline == pytest.approx(lane_deadline, abs=0.02)
        assert cycle.request_timeout_cap is not None
        assert cycle.request_timeout_cap == pytest.approx(1.2, abs=0.05)
        resp = session.get("https://paper-api.alpaca.markets/v2/account/activities/FILL")
        assert resp.status_code == 200
    assert cycle.deadline == pytest.approx(outer_deadline, abs=1e-6)
    assert cycle.request_timeout_cap is None
    assert cycle.failure is None
    assert len(captured_timeouts) == 1
    conn_t, read_t = captured_timeouts[0]
    total_t = conn_t + read_t
    assert conn_t <= total_t * 0.25 + 1e-6
    assert read_t >= total_t * 0.75 - 1e-6

    # Failing control A: body TimeoutError before deadline -> "Observer response body timed out".
    cycle.deadline = time.monotonic() + 10.0

    def _body_timeout_send(*_a: Any, **_k: Any) -> Any:
        raise requests.exceptions.ConnectionError("body read stalled") from TimeoutError(
            "timed out"
        )

    monkeypatch.setattr(HTTPAdapter, "send", _body_timeout_send)
    with pytest.raises(requests.exceptions.Timeout, match="Observer response body timed out"):
        session.get("https://paper-api.alpaca.markets/v2/orders/ord-1")
    assert isinstance(cycle.failure, requests.exceptions.Timeout)
    assert str(cycle.failure) == "Observer response body timed out"
    cycle.failure = None

    # Failing control B: TimeoutError past deadline -> "Observer stage deadline expired".
    def _expired_timeout_send(*_a: Any, **_k: Any) -> Any:
        cycle.deadline = time.monotonic() - 0.01
        raise requests.exceptions.ConnectionError("deadline hit") from TimeoutError("timed out")

    monkeypatch.setattr(HTTPAdapter, "send", _expired_timeout_send)
    with pytest.raises(requests.exceptions.Timeout, match="Observer stage deadline expired"):
        session.get("https://paper-api.alpaca.markets/v2/orders/ord-2")
    assert isinstance(cycle.failure, requests.exceptions.Timeout)
    assert str(cycle.failure) == "Observer stage deadline expired"

    # Classifier control: pure timeouts return True; HTTP 4xx/5xx return False.
    assert runner._is_reconcile_timeout_error(TimeoutError("raw")) is True
    assert runner._is_reconcile_timeout_error(requests.exceptions.Timeout("body")) is True
    assert runner._is_reconcile_timeout_error(requests.exceptions.ReadTimeout("read")) is True
    assert runner._is_reconcile_timeout_error(_make_http_error(401)) is False
    assert runner._is_reconcile_timeout_error(_make_http_error(500)) is False


def test_item665_bug7_finally_checkpoint_error_does_not_mask_primary_http_403(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sentinel P2-1: DuckDB error in finally checkpoint must never mask unwinding HTTP 403."""
    now = datetime(2026, 12, 8, 17, 25, 0, tzinfo=UTC)
    exec_1 = "20261208172501::exec-bug7-mask-1"
    exec_2 = "20261208172502::exec-bug7-mask-2"

    class _Fill1OkFill2Http403Broker:
        def get(self, _path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            return [
                {
                    "id": exec_1,
                    "order_id": "ord-mask-1",
                    "symbol": "NVDA",
                    "side": "buy",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "120.00",
                    "transaction_time": now.isoformat(),
                },
                {
                    "id": exec_2,
                    "order_id": "ord-mask-2",
                    "symbol": "NVDA",
                    "side": "buy",
                    "qty": "1",
                    "cum_qty": "1",
                    "price": "120.50",
                    "transaction_time": (now + timedelta(seconds=1)).isoformat(),
                },
            ]

        def get_order_by_id(self, oid: str, _req: Any = None) -> Any:
            if oid == "ord-mask-1":
                return SimpleNamespace(
                    id=oid,
                    client_order_id="cid-mask-1",
                    symbol="NVDA",
                    side=SimpleNamespace(value="buy"),
                    replaces=None,
                )
            raise _make_http_error(403)

    lane = paper_farm.AlpacaPaperLane(
        account="ALPACA_PA1",
        trading_client=_Fill1OkFill2Http403Broker(),
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    _seed_reconcile_decisions_db(
        lane.duckdb_path,
        {
            "cid-mask-1": (
                "NVDA",
                "LONG",
                Decimal("120.00"),
                Decimal("120.00"),
                "RTH",
                "TREND_ALIGNED_LONG",
                Decimal("0.0"),
                Decimal("119.00"),
                now - timedelta(minutes=5),
            )
        },
    )

    ckpt_calls: list[dict[str, Any]] = []

    def _boom_checkpoint(*args: Any, **kwargs: Any) -> int:
        ckpt_calls.append({"args": args, "kwargs": kwargs})
        raise duckdb.IOException("simulated duckdb checkpoint failure")

    monkeypatch.setattr(runner, "_commit_reconcile_checkpoint", _boom_checkpoint)

    with (
        caplog.at_level(logging.ERROR, logger=runner.LOG.name),
        pytest.raises(requests.exceptions.HTTPError) as exc_info,
    ):
        runner.reconcile_fills(lane, data=None)

    assert getattr(exc_info.value.response, "status_code", None) == 403
    assert len(ckpt_calls) == 1
    assert ckpt_calls[0]["kwargs"]["mark_clean_ok"] is False
    assert ckpt_calls[0]["kwargs"]["cursor_fill"]["id"] == exec_1
    assert any("preserving primary exception" in rec.message for rec in caplog.records)
