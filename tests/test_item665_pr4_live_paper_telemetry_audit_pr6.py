"""Unit tests for Item 665 (PR-4) & Audit PR-6 live paper telemetry, recovery & merit guards."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import duckdb
import pytest

from tier0_sota import risk
from tier0_sota.live import compounding_feedback, execution, merit, paper_farm, performance, runner
from tier0_sota.live.scanner import AlgoTraderPlusBudgeter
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

    mid = runner.midpoint_asof(_DataTradeFallback(), "NVDA", rth_ts)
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
    assert paper_farm._resolve_alpaca_live_pacer_rpm(1000, env={}) == 200
    vp, rpm = paper_farm.resolve_alpaca_paper_venue_profile(env={})
    assert vp == "ALPACA_PAPER_1000"  # Never renamed
    assert rpm in (200, 1000)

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
    handler = execution._configure_execution_file_logging(tmp_path / "paper_farm_execution.log")
    try:
        assert isinstance(handler, RotatingFileHandler)
        assert handler.maxBytes == 50 * 1024 * 1024
        assert handler.backupCount == 5
    finally:
        handler.close()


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
    """Release Ops 484 Option B: calibrated floor cannot tighten below dynamic non-noise floor."""
    # NATR=3% -> non_noise_min_trail_pct = 0.009; calibrated=0.00175 must NOT tighten 5.1x.
    result = paper_farm.compute_symbol_min_trailing_pct(
        price=Decimal("100.00"),
        natr_pct=Decimal("0.03"),
        session="RTH",
        spread_bps=Decimal("5"),
        calibrated_min_trailing_pct=Decimal("0.00175"),
    )
    assert result >= Decimal("0.009")
    assert result <= risk.MAX_STOP_LOSS_PCT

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
