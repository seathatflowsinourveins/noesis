"""Adversarial regression tests for Wave 5 Sentinel R2 (10 P1 + 1 P2 counterexamples).

Covers every counterexample reproduced by the independent GPT-6.3 Astra (high) re-audit:
1. Post-alert grader: 30 same-day -250 bps outcomes with forged 22-session/+120 bps summary.
2. Compounding optimizer: `model_copy(update=...)` bypass + PBO 0.80/None receipt tamper.
3. Compounding optimizer: single 45m bar on 60m horizon returning HOLD_HORIZON_CLOSE.
4. SIP capture: Sep 15 historical alert with caller `now_utc=alert_ts` invoking live `get_asset()`.
5. SIP capture: `EntrySipQuote` bool coercion of `(1, 0, "true")` bypassing strict SHORT checks.
6. SIP capture: missing/premature `graded_at` reaching optuna_ready + Oct 19 retro quarantine.
7. SIP capture: mixed missing classification erasing chase count + 3x -150 bps unclassified loss.
8. SIP capture (DuckDB): legacy pre-`classification` `alert_sip_outcomes` idempotent migration.
9. Catalyst research: explicit `omniroute-direct` accepting `"omniroute"`/`"changeme"` keys.
10. Lane wiring: `echo test`, unpinned image + `echo` digest, and `LOCKED_UPSTREAM_PINS = {}`.
11. DSPy CLI: Google Hydrogen & Anthropic Sonnet invocations verify requested `--model`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pandas_market_calendars as mcal
import pytest
from evals.lane_upstream_wiring.verify_lane_wiring import (
    _verify_promptfoo_workflow_yaml,
    _verify_terminal_manifest_ast_pin,
)
from pydantic import ValidationError

from tier0_sota.catalyst_research import (
    OMNIROUTE_EMERGENCY_FALLBACK_ENV,
    OmniRouteDirectPolicyError,
    resolve_omniroute_direct_config,
    run_catalyst_dspy_reflection,
)
from tier0_sota.live.ranking_contract import compute_tv_alert_event_id
from tier0_sota.tv import alert_after_compounding_optimizer as opt
from tier0_sota.tv import post_alert_grader as grader
from tier0_sota.tv import sip_alert_outcome_capture as sip
from tier0_sota.tv import subsecond_ignition as subsec

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubObj:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


class _StubDataClient:
    def __init__(
        self,
        *,
        quotes: dict[str, list[Any]],
        trades: dict[str, list[Any]],
        daily_bars: dict[str, list[Any]],
        bars: dict[str, list[Any]],
    ) -> None:
        self._quotes = quotes
        self._trades = trades
        self._daily_bars = daily_bars
        self._bars = bars

    def get_stock_quotes(self, req: Any) -> dict[str, list[Any]]:
        sym = req.symbol_or_symbols
        return {sym: list(self._quotes.get(sym, []))}

    def get_stock_trades(self, req: Any) -> dict[str, list[Any]]:
        sym = req.symbol_or_symbols
        return {sym: list(self._trades.get(sym, []))}

    def get_stock_bars(self, req: Any) -> dict[str, list[Any]]:
        sym = req.symbol_or_symbols
        tf_str = str(getattr(req, "timeframe", "")).lower()
        if "day" in tf_str:
            return {sym: list(self._daily_bars.get(sym, []))}
        return {sym: list(self._bars.get(sym, []))}


class _RecordingTradingClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_asset(self, symbol: str) -> Any:
        self.calls.append(symbol)
        return _StubObj(symbol=symbol, shortable=True, easy_to_borrow=True)


# --- #1: Post-alert grader recomputes sessions & expectancy from mature_recs -------------------


def test_r2_p1_01_forged_summary_same_day_negative_returns_rejected() -> None:
    """30 same-day -250 bps outcomes with forged 22-session/+120 bps summary fail closed."""
    t1 = subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    t2 = subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    recs = [
        grader.PostAlertGradedOutcome(
            alert_id=f"forged_{i}",
            symbol="NVDA",
            track=t1,
            side="LONG",
            alert_ts_utc="2026-09-15T14:30:00+00:00",
            entry_price="100.00",
            rule612_stop_price="98.00",
            rule612_survived=False,
            horizon_returns_bps={"T+60m": "-250.0000"},
            mfe_bps="5.0000",
            mae_bps="-260.0000",
            net_bps="-250.0000",
            net_r_multiple="-1.2500",
            time_to_mfe_secs=10.0,
            classification="TRUE_EARLY_META_TREND",
            highest_lossless_tier_reached="NONE",
            mtf_agreement="FULL_ALIGN",
        )
        for i in range(30)
    ]
    manifest = grader.PostAlertGraderManifest(
        mode="FIT_PREWALL",
        by_track={
            t1: grader.TrackGradeSummary(
                track=t1,
                total_alerts=30,
                usable_denominator=30,
                nyse_sessions_observed=22,  # forged! actual=1
                classification_counts={
                    "TRUE_EARLY_META_TREND": 30,
                    "POST_INCENTIVE_CHASE_TRAP": 0,
                    "FALSE_ALARM_NOISE": 0,
                    "PENDING_OUTCOME": 0,
                },
                mean_net_bps="120.0000",  # forged! actual=-250.0000
                mean_mfe_bps="150.0000",
                mean_mae_bps="-20.0000",
                mean_r_multiple="0.6000",
                promotion_gate_status="ELIGIBLE_FOR_AB_EVALUATION",
            ),
            t2: grader.TrackGradeSummary(
                track=t2,
                total_alerts=0,
                usable_denominator=0,
                nyse_sessions_observed=0,
                classification_counts={
                    "TRUE_EARLY_META_TREND": 0,
                    "POST_INCENTIVE_CHASE_TRAP": 0,
                    "FALSE_ALARM_NOISE": 0,
                    "PENDING_OUTCOME": 0,
                },
                mean_net_bps=None,
                mean_mfe_bps=None,
                mean_mae_bps=None,
                mean_r_multiple=None,
                promotion_gate_status="INSUFFICIENT_SAMPLE",
            ),
        },
        records=recs,
    )
    payload = grader.build_compounding_tuner_payload(manifest, cpcv_pbo_by_track={t1: 0.10})
    t1_slice = payload.by_track[t1]
    assert t1_slice.promotion_authorized is False
    assert t1_slice.nyse_sessions_observed == 1
    assert t1_slice.mean_net_bps == -250.0
    assert "SUMMARY_METRICS_MISMATCH" in t1_slice.promotion_refusal_reasons
    assert "INSUFFICIENT_NYSE_SESSIONS" in t1_slice.promotion_refusal_reasons
    assert "NON_POSITIVE_MEAN_NET_BPS" in t1_slice.promotion_refusal_reasons


# --- #2: Compounding optimizer re-validates floors inside evaluation & receipt acceptance ------


def _sample_trades(n: int, net_bps: Decimal = Decimal("45.0000")) -> list[opt.SimulatedTradeResult]:
    nyse_days = [
        ts.date()
        for ts in mcal.get_calendar("NYSE").valid_days(
            start_date="2026-08-03", end_date="2026-09-30"
        )
    ]
    out: list[opt.SimulatedTradeResult] = []
    for i in range(n):
        d = nyse_days[i % len(nyse_days)]
        ts = datetime(d.year, d.month, d.day, 14, 30, tzinfo=UTC)
        out.append(
            opt.SimulatedTradeResult(
                case_id=f"c_{i}",
                symbol="NVDA",
                side="LONG",
                entry_ts_utc=ts,
                exit_ts_utc=ts + timedelta(minutes=30),
                entry_price=Decimal("100.00"),
                exit_price=Decimal("100.50"),
                initial_stop_price=Decimal("98.00"),
                final_stop_price=Decimal("100.10"),
                gross_return_bps=net_bps + Decimal("5.0000"),
                total_cost_bps=Decimal("5.0000"),
                net_return_bps=net_bps,
                net_r_multiple=Decimal("0.5000"),
                exit_reason="HOLD_HORIZON_CLOSE",
                max_tier_reached=1,
                tier1_partial_taken=False,
                lossless_be_armed=True,
                is_chase_trap=False,
            )
        )
    return out


def _sample_cohort(admitted: int = 20, expectancy: Decimal = Decimal("45.0000")) -> Any:
    return opt.summarize_trade_results(
        _sample_trades(admitted, net_bps=expectancy),
        total_records=admitted,
        rejected_stale=0,
        ungraded_no_bars=0,
    )


def test_r2_p1_02_model_copy_config_bypass_and_tampered_pbo_receipt_rejected() -> None:
    """`model_copy(update=...)` cannot relax floors in evaluation or receipt acceptance."""
    tampered_cfg = opt.OosFalsificationConfig().model_copy(
        update={
            "min_oos_trades": 10,
            "min_consensus_oos_trades": 5,
            "min_oos_nyse_sessions": 5,
            "min_oos_coverage_ratio": Decimal("0.10"),
            "max_cpcv_pbo": 0.90,
            "allow_pbo_unavailable": True,
        }
    )
    oos_20 = _sample_cohort(admitted=20, expectancy=Decimal("45.0000"))
    base_20 = _sample_cohort(admitted=20, expectancy=Decimal("10.0000"))
    trades_20 = _sample_trades(20)
    wf_fold = opt.CausalWalkForwardFold(
        fold_index=0,
        train_start_utc=datetime(2026, 8, 3, 14, 30, tzinfo=UTC),
        train_end_utc=datetime(2026, 8, 20, 20, 0, tzinfo=UTC),
        purge_gap_sec=3600,
        embargo_sec=900,
        val_start_utc=datetime(2026, 8, 21, 14, 30, tzinfo=UTC),
        val_end_utc=datetime(2026, 9, 25, 20, 0, tzinfo=UTC),
    )
    fold = opt.WalkForwardFoldResult(
        fold=wf_fold,
        purged_train_count=0,
        train_records_count=20,
        val_records_count=20,
        n_trials=4,
        best_train_objective=45.0,
        best_params=opt.DEFAULT_STATIC_TRAILING_PARAMS,
        train_metrics=oos_20,
        val_metrics=oos_20,
        baseline_val_metrics=base_20,
    )
    report = opt._evaluate_oos_falsification(
        fold_results=[fold],
        oos_metrics=oos_20,
        consensus_oos_metrics=oos_20,
        baseline_consensus_oos_metrics=base_20,
        baseline_oos_metrics=base_20,
        oos_trades=trades_20,
        consensus_oos_trades=trades_20,
        config=tampered_cfg,
        n_trials_per_fold=4,
        fold_cpcv_pbo=0.20,
    )
    assert report.passed is False
    assert "INSUFFICIENT_OOS_TRADES" in report.rejection_reasons

    # Manipulated receipts with PBO=0.80, PBO=None, forged fold totals, or False checks
    # MUST be rejected by BOTH model validation and assert_calibration_accepted.
    oos_35 = _sample_cohort(admitted=35, expectancy=Decimal("45.0000"))
    base_35 = _sample_cohort(admitted=35, expectancy=Decimal("10.0000"))
    trades_35 = _sample_trades(35)
    fold_35 = opt.WalkForwardFoldResult(
        fold=wf_fold,
        purged_train_count=0,
        train_records_count=35,
        val_records_count=35,
        n_trials=4,
        best_train_objective=45.0,
        best_params=opt.DEFAULT_STATIC_TRAILING_PARAMS,
        train_metrics=oos_35,
        val_metrics=oos_35,
        baseline_val_metrics=base_35,
    )
    ok_report = opt._evaluate_oos_falsification(
        fold_results=[fold_35],
        oos_metrics=oos_35,
        consensus_oos_metrics=oos_35,
        baseline_consensus_oos_metrics=base_35,
        baseline_oos_metrics=base_35,
        oos_trades=trades_35,
        consensus_oos_trades=trades_35,
        config=opt.OosFalsificationConfig(),
        n_trials_per_fold=4,
        fold_cpcv_pbo=0.20,
    )
    assert ok_report.passed is True

    valid_receipt = opt.WalkForwardCalibrationReceipt(
        generated_at_utc="2026-10-01T20:00:00+00:00",
        mode="prewall_pit",
        as_of_utc="2026-10-01T20:00:00+00:00",
        verdict="ACCEPTED",
        accepted=True,
        risk_kernel_sha256=opt.EXPECTED_RISK_KERNEL_SHA256,
        input_records_sha256="a" * 64,
        input_bars_sha256="b" * 64,
        seed=42,
        n_trials_per_fold=4,
        n_folds=1,
        search_space=opt.OptimizerSearchSpace(),
        falsification_config=opt.OosFalsificationConfig(),
        baseline_params=opt.DEFAULT_STATIC_TRAILING_PARAMS,
        recommended_params=opt.DEFAULT_STATIC_TRAILING_PARAMS,
        oos_metrics=oos_35,
        consensus_oos_metrics=oos_35,
        baseline_consensus_oos_metrics=base_35,
        baseline_oos_metrics=base_35,
        fold_results=(fold_35,),
        falsification=ok_report,
    )
    opt.assert_calibration_accepted(valid_receipt)

    # R3 P1 #1a: Sole 20-trade validation fold claiming 35 admitted trades MUST fail closed
    # on BOTH JSON/model revalidation AND assert_calibration_accepted!
    mismatched_fold_payload = valid_receipt.model_dump(mode="json")
    mismatched_fold_payload["fold_results"] = [fold.model_dump(mode="json")]
    with pytest.raises(ValidationError, match="ACCEPTED calibration must satisfy"):
        opt.WalkForwardCalibrationReceipt.model_validate(mismatched_fold_payload)
    copied_mismatched_fold = valid_receipt.model_copy(update={"fold_results": (fold,)})
    with pytest.raises(opt.FalsificationRejectionError):
        opt.assert_calibration_accepted(copied_mismatched_fold)

    # R4 P1 #1: Forged fold capacity (val_metrics.admitted_trades=35 while val_records_count=20
    # and total_records=20) MUST fail BOTH JSON revalidation and assert_calibration_accepted!
    forged_val_metrics = oos_35.model_copy(update={"total_records": 20})
    forged_cap_fold = fold_35.model_copy(
        update={"val_records_count": 20, "val_metrics": forged_val_metrics}
    )
    forged_cap_payload = valid_receipt.model_dump(mode="json")
    forged_cap_payload["fold_results"] = [forged_cap_fold.model_dump(mode="json")]
    with pytest.raises(ValidationError, match="ACCEPTED calibration must satisfy"):
        opt.WalkForwardCalibrationReceipt.model_validate(forged_cap_payload)
    copied_forged_cap = valid_receipt.model_copy(update={"fold_results": (forged_cap_fold,)})
    with pytest.raises(opt.FalsificationRejectionError):
        opt.assert_calibration_accepted(copied_forged_cap)

    # R3 P1 #1b: Copied receipt with checks["min_oos_trades"]=False or cpcv_pbo_credible=False
    # MUST be rejected by assert_calibration_accepted!
    for bad_check_key in ("min_oos_trades", "cpcv_pbo_credible"):
        bad_checks = dict(ok_report.checks)
        bad_checks[bad_check_key] = False
        copied_bad_check = valid_receipt.model_copy(
            update={"falsification": ok_report.model_copy(update={"checks": bad_checks})}
        )
        with pytest.raises(opt.FalsificationRejectionError):
            opt.assert_calibration_accepted(copied_bad_check)

    tampered_pbo_80 = valid_receipt.model_copy(
        update={
            "falsification_config": tampered_cfg,
            "falsification": ok_report.model_copy(update={"fold_cpcv_pbo": 0.80}),
        }
    )
    with pytest.raises(opt.FalsificationRejectionError, match="CPCV_PBO_OVERFIT_RISK|REJECTED"):
        opt.assert_calibration_accepted(tampered_pbo_80)

    tampered_pbo_none = valid_receipt.model_copy(
        update={
            "falsification_config": tampered_cfg,
            "falsification": ok_report.model_copy(update={"fold_cpcv_pbo": None}),
        }
    )
    with pytest.raises(opt.FalsificationRejectionError, match="CPCV_PBO_UNAVAILABLE|REJECTED"):
        opt.assert_calibration_accepted(tampered_pbo_none)


# --- #3: Single 45m bar on 60m horizon must not return HOLD_HORIZON_CLOSE ----------------------


def test_r2_p1_03_single_45m_bar_on_60m_horizon_returns_none() -> None:
    """A single 45-minute bar on a 60-minute horizon fails closed (None, not HOLD_HORIZON_CLOSE)."""
    rec_ts = datetime(2026, 9, 10, 14, 30, tzinfo=UTC)
    ev_id = compute_tv_alert_event_id(
        alert_type="BAR_45M",
        symbol="NVDA",
        side="BUY",
        bar_timeframe="1m",
        bar_close_utc_ms=int(rec_ts.timestamp() * 1000),
        event_disposition="DIAGNOSTIC",
    )
    rec = opt.AlertAfterPlaybackRecord(
        case_id="BAR_45M_CASE",
        event_id=ev_id,
        symbol="NVDA",
        side="LONG",
        early_alert_ts_utc=rec_ts - timedelta(seconds=10),
        alert_after_ts_utc=rec_ts,
        entry_price=Decimal("100.00"),
        max_hold_minutes=60,
    )
    bar_45m = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_open_ts_utc=rec_ts,
        bar_ts_utc=rec_ts + timedelta(minutes=45),
        open=Decimal("100.00"),
        high=Decimal("100.50"),
        low=Decimal("99.80"),
        close=Decimal("100.30"),
    )
    res = opt.simulate_record_with_tiered_params(
        rec,
        [bar_45m],
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=rec_ts + timedelta(hours=2),
    )
    assert res is None


# --- #4: Historical Sep 15 alert with caller now_utc=alert_ts refuses live get_asset() ---------


def test_r2_p1_04_historical_alert_with_caller_now_utc_refuses_live_get_asset() -> None:
    """Historical Sep 15 alert never calls live `get_asset()` even if `now_utc=alert_ts`."""
    alert_ts = datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC)
    daily_bars = [
        _StubObj(
            timestamp=datetime(2026, 9, d, 20, 0, tzinfo=UTC),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1_000_000,
        )
        for d in (1, 2, 3, 4, 8, 9, 10, 11, 14)
    ]
    data_stub = _StubDataClient(
        quotes={
            "NVDA": [
                _StubObj(
                    bid_price=99.98,
                    ask_price=100.02,
                    timestamp=alert_ts - timedelta(seconds=2),
                )
            ]
        },
        trades={"NVDA": [_StubObj(price=100.00, timestamp=alert_ts - timedelta(seconds=1))]},
        daily_bars={"NVDA": daily_bars},
        bars={
            "NVDA": [
                _StubObj(
                    timestamp=datetime(2026, 9, 15, 14, 25, 0, tzinfo=UTC),
                    open=100.0,
                    high=101.0,
                    low=99.5,
                    close=100.5,
                    volume=50_000,
                )
            ]
        },
    )
    trading_stub = _RecordingTradingClient()
    clock_t = [1000.0]
    adapter = sip.AlpacaSipCaptureAdapter(
        data_client=data_stub,
        trading_client=trading_stub,
        token_bucket=sip.AlpacaReadTokenBucket(
            max_rpm=Decimal("10"),
            clock_fn=lambda: clock_t[0],
            sleep_fn=lambda s: clock_t.__setitem__(0, clock_t[0] + s),
        ),
    )
    quote = adapter.capture_entry_sip_quote(
        event_id="e" * 64,
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        include_borrow_status=True,
        now_utc=alert_ts,  # caller attempts to forge now_utc == alert_ts!
    )
    assert trading_stub.calls == []
    assert quote.shortable is None
    assert quote.easy_to_borrow is None


# --- #5: EntrySipQuote rejects non-bool (1, 0, "true") strictly at construction ----------------


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("shortable", 1),
        ("ssr_active", 0),
        ("easy_to_borrow", "true"),
        ("shortable", "1"),
    ],
)
def test_r2_p1_05_entry_sip_quote_rejects_non_bool_coercion(
    field_name: str, bad_value: Any
) -> None:
    """`EntrySipQuote` rejects int/str bool coercion on shortable/ssr_active/easy_to_borrow."""
    kwargs: dict[str, Any] = {
        "event_id": "a" * 64,
        "feed": "sip",
        "bid": Decimal("100.00"),
        "ask": Decimal("100.04"),
        "mid": Decimal("100.020000"),
        "spread_bps": Decimal("3.9992"),
        "quote_age_sec": Decimal("1.0000"),
        "quote_book_state": "TWO_SIDED_VALID",
        "quote_ts_utc": datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
        field_name: bad_value,
    }
    with pytest.raises(ValidationError, match="strict bool"):
        sip.EntrySipQuote(**kwargs)


# --- #6: Missing/premature graded_at & Oct 19 retrospective quarantine blocked -----------------


def test_r2_p1_06_missing_or_premature_graded_at_and_retrospective_quarantine_blocked() -> None:
    """Missing/premature graded_at fails closed; Oct 19 grades block Oct 1 retro quarantine."""
    nyse_22 = [
        ts.date()
        for ts in mcal.get_calendar("NYSE").valid_days(
            start_date="2026-08-03", end_date="2026-09-30"
        )
    ][:22]

    # Case A: 32 rows missing graded_at -> optuna_ready=False
    missing_rows: list[dict[str, Any]] = [
        {
            "event_id": f"{i:064x}",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": datetime(
                nyse_22[i % 22].year,
                nyse_22[i % 22].month,
                nyse_22[i % 22].day,
                15,
                i % 60,
                tzinfo=UTC,
            ),
            "maturity_state": "MATURE_GRADED",
            "classification": "TRUE_EARLY_META_TREND",
            "net_return_bps": Decimal("90"),
        }
        for i in range(32)
    ]
    v_missing = sip.evaluate_per_track_readiness(
        missing_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_missing.optuna_ready is False
    assert v_missing.mature_n == 0
    assert "MISSING_OR_PREMATURE_GRADED_AT" in v_missing.failure_reasons

    # Case B: 32 prematurely graded rows (graded_at = fired + 5m on 15m horizon) -> fail closed
    premature_rows = [
        {
            **r,
            "graded_at": r["fired_at_utc"] + timedelta(minutes=5),
        }
        for r in missing_rows
    ]
    v_premature = sip.evaluate_per_track_readiness(
        premature_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_premature.optuna_ready is False
    assert v_premature.mature_n == 0
    assert "MISSING_OR_PREMATURE_GRADED_AT" in v_premature.failure_reasons

    # Case C: Oct 1 alerts graded on Oct 19 MUST NOT trigger retrospective quarantine on Oct 1!
    oct1_fired = datetime(2026, 10, 1, 14, 30, tzinfo=UTC)
    oct19_graded = datetime(2026, 10, 19, 15, 0, tzinfo=UTC)
    retro_outcomes = [
        {
            "event_id": f"{100 + i:064x}",
            "symbol": "TOXIC",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": oct1_fired + timedelta(minutes=i * 5),
            "graded_at": oct19_graded,
            "maturity_state": "MATURE_GRADED",
            "classification": "POST_INCENTIVE_CHASE_TRAP",
            "net_return_bps": Decimal("-180"),
            "stopped_out_before_be": True,
        }
        for i in range(3)
    ]
    q_oct1 = sip.evaluate_symbol_quarantines(
        retro_outcomes,
        horizon="15m",
        as_of_utc=datetime(2026, 10, 1, 18, 0, tzinfo=UTC),
    )
    assert q_oct1 == ()


# --- #7: Mixed missing classification preserves chase count + unclassified losses quarantined --


def test_r2_p1_07_mixed_classification_preserves_chase_and_quarantines_unclassified_losses() -> (
    None
):
    """Observed chase count is preserved when other rows lack classification; losses quarantine."""
    nyse_22 = [
        ts.date()
        for ts in mcal.get_calendar("NYSE").valid_days(
            start_date="2026-08-03", end_date="2026-09-30"
        )
    ][:22]
    mixed_rows: list[dict[str, Any]] = []
    for i in range(30):
        d = nyse_22[i % 22]
        fired = datetime(d.year, d.month, d.day, 15, i % 60, tzinfo=UTC)
        row: dict[str, Any] = {
            "event_id": f"{200 + i:064x}",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": fired,
            "graded_at": fired + timedelta(minutes=20),
            "maturity_state": "MATURE_GRADED",
            "net_return_bps": Decimal("60"),
        }
        if i < 15:
            row["classification"] = "POST_INCENTIVE_CHASE_TRAP"
        # rows 15..29 omit classification intentionally
        mixed_rows.append(row)

    v_mixed = sip.evaluate_per_track_readiness(
        mixed_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert v_mixed.optuna_ready is False
    assert v_mixed.chase_count == 15  # NEVER erased to 0!
    assert "MISSING_OR_INVALID_CLASSIFICATION" in v_mixed.failure_reasons

    # 3x -150 bps missing-classification outcomes MUST trigger symbol quarantine!
    t0 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    unclassified_loss_rows = [
        {
            "event_id": f"{300 + i:064x}",
            "symbol": "LOSSY",
            "track": 1,
            "horizon": "15m",
            "fired_at_utc": t0 + timedelta(minutes=i * 5),
            "graded_at": t0 + timedelta(minutes=i * 5 + 20),
            "maturity_state": "MATURE_GRADED",
            "classification": None,
            "net_return_bps": Decimal("-150"),
        }
        for i in range(3)
    ]
    entries = sip.evaluate_symbol_quarantines(
        unclassified_loss_rows,
        horizon="15m",
        as_of_utc=t0 + timedelta(hours=1),
    )
    assert len(entries) == 1
    assert entries[0].symbol == "LOSSY"
    assert "HIGH_ADVERSE_FAILURE_RATE" in entries[0].reasons


# --- #8 (CRITICAL): DuckDB legacy table migration adds `classification` idempotently -----------


def test_r2_p1_08_duckdb_legacy_table_migrates_classification_column_idempotently() -> None:
    """Pre-existing DuckDB `alert_sip_outcomes` without `classification` migrates cleanly."""
    con = duckdb.connect(":memory:")
    try:
        # Execute the first 3 DDLs (events, quotes, forward bars) and create a LEGACY
        # `alert_sip_outcomes` table WITHOUT the `classification` column.
        for ddl in sip._DUCKDB_DDL[:-1]:
            con.execute(ddl)
        con.execute(
            """
            CREATE TABLE alert_sip_outcomes (
                event_id VARCHAR(64) NOT NULL REFERENCES alert_events_canonical(event_id),
                horizon VARCHAR NOT NULL,
                maturity_state VARCHAR NOT NULL,
                bars_evaluated INTEGER NOT NULL DEFAULT 0,
                expected_bars INTEGER NOT NULL DEFAULT 0,
                fwd_return_bps DECIMAL(12, 4),
                mfe_bps DECIMAL(12, 4),
                mae_bps DECIMAL(12, 4),
                eff_spread_bps DECIMAL(12, 4),
                borrow_cost_bps DECIMAL(12, 4),
                net_return_bps DECIMAL(12, 4),
                execution_state VARCHAR,
                unfilled_collar_exposure BOOLEAN NOT NULL DEFAULT FALSE,
                ffill_no_trade BOOLEAN NOT NULL DEFAULT FALSE,
                graded_at TIMESTAMPTZ NOT NULL,
                PRIMARY KEY (event_id, horizon)
            )
            """
        )
        cols_before = {
            row[1] for row in con.execute("PRAGMA table_info('alert_sip_outcomes')").fetchall()
        }
        assert "classification" not in cols_before

        # Instantiating SipCaptureStore twice verifies idempotent ALTER TABLE migration.
        store = sip.SipCaptureStore(con)
        sip.SipCaptureStore(con)
        cols_after = {
            row[1] for row in con.execute("PRAGMA table_info('alert_sip_outcomes')").fetchall()
        }
        assert "classification" in cols_after

        fired = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
        ev = sip.CanonicalAlertEvent(
            event_id="f" * 64,
            source="tv_cloud_alerts_live_cache",
            symbol="NVDA",
            side="LONG",
            track=1,
            fired_at_utc=fired,
            data_origin="LIVE_SIP_PROSPECTIVE",
        )
        store.upsert_alert_event(ev)
        rec = sip.SipHorizonOutcomeRecord(
            event_id=ev.event_id,
            horizon="15m",
            maturity_state="MATURE_GRADED",
            bars_evaluated=15,
            expected_bars=15,
            fwd_return_bps=Decimal("100.0000"),
            mfe_bps=Decimal("120.0000"),
            mae_bps=Decimal("-10.0000"),
            eff_spread_bps=Decimal("4.0000"),
            borrow_cost_bps=Decimal("0.0000"),
            net_return_bps=Decimal("96.0000"),
            execution_state="HELD_TO_HORIZON",
            classification="TRUE_EARLY_META_TREND",
            graded_at=fired + timedelta(minutes=20),
        )
        store.upsert_sip_outcome(rec)
        stored = con.execute(
            "SELECT classification FROM alert_sip_outcomes WHERE event_id = ?",
            [ev.event_id],
        ).fetchone()
        assert stored == ("TRUE_EARLY_META_TREND",)
    finally:
        con.close()


# --- #9: Explicit omniroute-direct rejects placeholder keys before reachability probe ----------


@pytest.mark.parametrize("placeholder_key", ["omniroute", "changeme", "dummy", "placeholder"])
def test_r2_p1_09_explicit_omniroute_direct_rejects_placeholder_keys(
    placeholder_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit `omniroute-direct` refuses placeholder keys unconditionally before socket probe."""
    env = {OMNIROUTE_EMERGENCY_FALLBACK_ENV: "false"}
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        resolve_omniroute_direct_config(api_key=placeholder_key, env=env)

    probe_called = False

    def _forbid_probe(*_args: Any, **_kwargs: Any) -> bool:
        nonlocal probe_called
        probe_called = True
        return True

    import evals.catalyst_research_eval as cat_eval

    monkeypatch.setattr(cat_eval, "endpoint_reachable", _forbid_probe)
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        run_catalyst_dspy_reflection(
            "earnings catalyst",
            offline=False,
            transport_mode="omniroute-direct",
            api_key=placeholder_key,
            env=env,
        )
    assert probe_called is False


# --- #10: Lane wiring rejects echo-wrapped CLI, unpinned image + echo digest, AST overwrite ----


def test_r2_p1_10_lane_wiring_rejects_echo_bypass_unpinned_image_and_ast_overwrite() -> None:
    """Promptfoo YAML check and terminal manifest AST check defeat adversarial spoof payloads."""
    real_wf = (REPO_ROOT / ".github/workflows/t4-promptfoo.yml").read_text(encoding="utf-8")
    assert (
        _verify_promptfoo_workflow_yaml(real_wf, package="promptfoo", pinned_version="0.127.0")
        is True
    )

    # Counterexample A: echo-wrapped `test "$(promptfoo --version)" = "0.127.0"`
    echo_cli_wf = real_wf.replace(
        'test "$(promptfoo --version)" = "0.127.0"',
        'echo test "$(promptfoo --version)" = "0.127.0"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(echo_cli_wf, package="promptfoo", pinned_version="0.127.0")
        is False
    )

    # Counterexample B: unpinned docker image paired with a separate `echo ...@sha256:...`
    digest_ref = (
        "ghcr.io/promptfoo/promptfoo@sha256:"
        "814334a8184f5b8513660c0aa0f297484d73fe118a86e9d59bfe353cedab7018"
    )
    unpinned_plus_echo_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    container:\n"
        "      image: ghcr.io/promptfoo/promptfoo:latest\n"
        "    steps:\n"
        "      - run: |\n"
        f"          echo {digest_ref}\n"
        '          test "$(promptfoo --version)" = "0.127.0"\n'
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            unpinned_plus_echo_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    unpinned_docker_run_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - run: |\n"
        f"          echo {digest_ref}\n"
        "          docker run --rm ghcr.io/promptfoo/promptfoo:latest /bin/sh -ec '\n"
        '            test "$(promptfoo --version)" = "0.127.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            unpinned_docker_run_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # Counterexample A2 (R3 P1 #2a): quoted `;` inside echo must not spoof standalone `test`
    quoted_semicolon_echo_wf = real_wf.replace(
        'test "$(promptfoo --version)" = "0.127.0"',
        'echo "skip; test $(promptfoo --version) = 0.127.0 ;"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            quoted_semicolon_echo_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # Counterexample B2 (R3 P1 #2b): shell override reassigning pinned image variable to `:latest`
    # after echoing its digest MUST fail closed!
    reassigned_image_var_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - env:\n"
        f"          PROMPTFOO_IMAGE: {digest_ref}\n"
        "        run: |\n"
        '          echo "$PROMPTFOO_IMAGE"\n'
        '          PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"\n'
        '          docker run --rm --entrypoint /bin/sh "$PROMPTFOO_IMAGE" -ec \'\n'
        '            test "$(promptfoo --version)" = "0.127.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            reassigned_image_var_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    export_override_wf = reassigned_image_var_wf.replace(
        'PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"',
        'export PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            export_override_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # R4 P1 #2a: Trailing comment before variable override MUST preserve newline boundary!
    comment_before_override_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - env:\n"
        f"          PROMPTFOO_IMAGE: {digest_ref}\n"
        "        run: |\n"
        '          echo "$PROMPTFOO_IMAGE" # log digest\n'
        '          PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"\n'
        '          docker run --rm --entrypoint /bin/sh "$PROMPTFOO_IMAGE" -ec \'\n'
        '            test "$(promptfoo --version)" = "0.127.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            comment_before_override_wf, package="promptfoo", pinned_version="0.127.0"
        )
        is False
    )

    # R4 P1 #2b: Appending `|| true` / `|| :` neutralizes the version check -> MUST fail closed!
    for neutralized_tail in ("|| true", "|| :"):
        neutralized_wf = real_wf.replace(
            'test "$(promptfoo --version)" = "0.127.0"',
            f'test "$(promptfoo --version)" = "0.127.0" {neutralized_tail}',
        )
        assert (
            _verify_promptfoo_workflow_yaml(
                neutralized_wf, package="promptfoo", pinned_version="0.127.0"
            )
            is False
        )

    # Counterexample C: subsequent `LOCKED_UPSTREAM_PINS = {}`, `.clear()`, nested `del`,
    # tuple unpacking, and chained `.get().pop()` MUST all fail closed!
    real_manifest = (REPO_ROOT / "src/tier0_sota/terminal/manifest.py").read_text(encoding="utf-8")
    assert (
        _verify_terminal_manifest_ast_pin(
            real_manifest, package="lightweight-charts", pinned_version="5.3.0"
        )
        is True
    )
    for bad_mutation in (
        "\nLOCKED_UPSTREAM_PINS = {}\n",
        "\nLOCKED_UPSTREAM_PINS.clear()\n",
        '\ndel LOCKED_UPSTREAM_PINS["lightweight-charts"]["version"]\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"]["version"] = "0.0.0"\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"].pop("version")\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"]["version"], = ("0",)\n',
        '\nLOCKED_UPSTREAM_PINS.get("lightweight-charts").pop("version")\n',
    ):
        assert (
            _verify_terminal_manifest_ast_pin(
                real_manifest + bad_mutation, package="lightweight-charts", pinned_version="5.3.0"
            )
            is False
        )


# --- #11 (P2): DSPy CLI verifies the exact requested --provider / --model ----------------------


@pytest.mark.parametrize(
    ("provider", "model", "expected_direct_model", "expected_api_base"),
    [
        (
            "google",
            "gemini-4-hydrogen",
            "gemini/gemini-4-hydrogen",
            "https://generativelanguage.googleapis.com/v1beta",
        ),
        (
            "anthropic",
            "claude-sonnet-5-5",
            "anthropic/claude-sonnet-5-5",
            "https://api.anthropic.com",
        ),
    ],
)
def test_r2_p2_11_dspy_cli_verifies_requested_provider_and_model(
    provider: str,
    model: str,
    expected_direct_model: str,
    expected_api_base: str,
) -> None:
    """DSPy CLI wires `--provider`/`--model` into verified LM target & API base."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals/dspy_self_reflect.py"),
            "--provider",
            provider,
            "--model",
            model,
            "--daily-budget-usd",
            "20.00",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["provider"] == provider
    assert payload["model"] == model
    assert payload["direct_model"] == expected_direct_model
    assert payload["direct_api_base"] == expected_api_base
