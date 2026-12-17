"""Offline walk-forward & fail-closed tests for Wave 27/48C compounding optimizer."""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas_market_calendars as mcal
import polars as pl
import pytest
from pydantic import ValidationError

from tier0_sota import risk as _risk
from tier0_sota.live.ranking_contract import compute_tv_alert_event_id
from tier0_sota.tv import alert_after_compounding_optimizer as opt
from tier0_sota.tv import post_alert_grader as pag
from tier0_sota.tv.publisher import build_subminute_alert_receipt
from tier0_sota.tv.subsecond_ignition import TRACK_1_TECHNICAL_SECTOR_MID_LARGE


@dataclass(frozen=True)
class _DuckBar:
    symbol: str
    bar_ts_utc: datetime
    close: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None


def _nyse_trading_days(start: date, end: date) -> list[date]:
    cal = mcal.get_calendar("NYSE")
    return [
        ts.date() for ts in cal.valid_days(start_date=start.isoformat(), end_date=end.isoformat())
    ]


def _build_synthetic_multi_regime_dataset(
    *,
    n_records: int = 108,
    base_start: datetime = datetime(2026, 7, 1, 14, 0, tzinfo=UTC),
    end_date: date = date(2026, 10, 1),
    alerts_per_session: int = 3,
    adverse_oos: bool = False,
    stale_mod: int = 4,
    chase_flag_all: bool = False,
    positive_final_close: bool = False,
) -> tuple[list[opt.AlertAfterPlaybackRecord], list[opt.AlertBarSnapshot]]:
    """Build multi-regime historical mover playback records & causal 1m OHLC bars on NYSE days."""
    symbols = ("NVDA", "AMD", "AVGO", "TSLA", "MRVL")
    records: list[opt.AlertAfterPlaybackRecord] = []
    bars: list[opt.AlertBarSnapshot] = []
    valid_days = _nyse_trading_days(base_start.date(), end_date)
    per_day = max(1, alerts_per_session)
    bar_step_min = 5 if per_day <= 4 else 2
    slot_step_min = 75 if per_day <= 4 else max(15, 300 // per_day)

    for i in range(n_records):
        sym = symbols[i % len(symbols)]
        side: opt.AlertSide = "LONG" if i % 3 != 2 else "SHORT"
        day_idx = i // per_day
        slot_idx = i % per_day
        session_day = valid_days[min(day_idx, len(valid_days) - 1)]
        total_min = 14 * 60 + slot_idx * slot_step_min
        alert_ts = datetime(
            session_day.year,
            session_day.month,
            session_day.day,
            total_min // 60,
            total_min % 60,
            tzinfo=UTC,
        )
        # Fast confirmations (15s) are clean momentum continuations; stale (105s) fade/fail!
        is_fast_confirm = (i % stale_mod) != (stale_mod - 1) if stale_mod >= 2 else True
        confirm_lag_sec = 15 if is_fast_confirm else 105
        early_ts = alert_ts - timedelta(seconds=confirm_lag_sec)

        entry_px = Decimal("100.00") + Decimal(i % 7) * Decimal("5.00")
        natr_pct = Decimal("0.0120") if (i % 2 == 0) else Decimal("0.0180")
        sign = Decimal("1") if side == "LONG" else Decimal("-1")

        # Determine regime outcome behavior
        is_late_regime = i >= (n_records * 2) // 3
        if adverse_oos and is_late_regime:
            # All OOS records drop straight through initial 2% stop
            path_mults = (
                (Decimal("-0.005"), Decimal("-0.025"), Decimal("-0.024"), Decimal("-0.024")),
                (Decimal("-0.024"), Decimal("-0.028"), Decimal("-0.028"), Decimal("-0.027")),
            )
        elif not is_fast_confirm or (i % 7 == 5):
            # Stale confirmations and ~14% fast failures stop out at -1.0R (-200 bps).
            path_mults = (
                (Decimal("0.002"), Decimal("0.003"), Decimal("-0.006"), Decimal("-0.005")),
                (Decimal("-0.005"), Decimal("-0.004"), Decimal("-0.024"), Decimal("-0.022")),
            )
        else:
            # Fast confirmed movers rally to +1.3R..+3.2R, pull back moderately, then mean-revert!
            # Tighter Tier-2/3 trail captures gains near peak; wide static default gives back.
            peak = Decimal("0.056") if (i % 3 == 0) else Decimal("0.030")
            pullback_low = peak - Decimal("0.008")
            retrace_end = Decimal("0.018") if positive_final_close else Decimal("0.002")
            final_close = Decimal("0.015") if positive_final_close else Decimal("-0.014")
            final_low = Decimal("0.014") if positive_final_close else Decimal("-0.015")
            path_mults = (
                (Decimal("0.002"), Decimal("0.016"), Decimal("-0.001"), Decimal("0.014")),
                (Decimal("0.014"), peak, Decimal("0.010"), peak - Decimal("0.003")),
                (peak - Decimal("0.003"), peak - Decimal("0.002"), pullback_low, pullback_low),
                (pullback_low, pullback_low, retrace_end, retrace_end),
                (retrace_end, retrace_end, final_low, final_close),
            )

        event_id = compute_tv_alert_event_id(
            alert_type="EARLY_EP_IGNITION",
            symbol=sym,
            side="BUY" if side == "LONG" else "SELL",
            bar_timeframe="1m",
            bar_close_utc_ms=int(alert_ts.timestamp() * 1000),
            event_disposition="DIAGNOSTIC",
        )
        records.append(
            opt.AlertAfterPlaybackRecord(
                case_id=f"W27_CASE_{i:03d}",
                event_id=event_id,
                symbol=sym,
                side=side,
                early_alert_ts_utc=early_ts,
                alert_after_ts_utc=alert_ts,
                entry_price=entry_px,
                natr_pct=natr_pct,
                entry_spread_bps=Decimal("4.0"),
                session="RTH",
                max_hold_minutes=45,
                track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                chase_flagged=chase_flag_all,
            )
        )

        for step_idx, (o_m, hi_m, lo_m, c_m) in enumerate(path_mults, start=1):
            bar_ts = alert_ts + timedelta(minutes=step_idx * bar_step_min)
            p_open = (entry_px * (Decimal("1") + sign * o_m)).quantize(Decimal("0.01"))
            p_close = (entry_px * (Decimal("1") + sign * c_m)).quantize(Decimal("0.01"))
            p_extr_a = (entry_px * (Decimal("1") + sign * hi_m)).quantize(Decimal("0.01"))
            p_extr_b = (entry_px * (Decimal("1") + sign * lo_m)).quantize(Decimal("0.01"))
            p_high = max(p_open, p_close, p_extr_a, p_extr_b)
            p_low = min(p_open, p_close, p_extr_a, p_extr_b)
            bars.append(
                opt.AlertBarSnapshot(
                    symbol=sym,
                    bar_ts_utc=bar_ts,
                    bar_interval_sec=60,
                    open=p_open,
                    high=p_high,
                    low=p_low,
                    close=p_close,
                    spread_bps=Decimal("4.0"),
                    natr_pct=natr_pct,
                )
            )

    records.sort(key=lambda r: (r.alert_after_ts_utc, r.case_id))
    bars.sort(key=lambda b: (b.symbol, b.bar_ts_utc))
    return records, bars


def test_optuna_walk_forward_beats_static_defaults_and_emits_receipt(tmp_path: Path) -> None:
    # Institutional default OosFalsificationConfig() (>= 30 OOS trades, >= 15 consensus tail,
    # >= 20 independent NYSE sessions, >= 60% mature coverage, > 0 net & monotonic objective,
    # 0.0 <= cpcv_pbo < 0.50 with allow_pbo_unavailable=False) MUST pass end-to-end!
    records, bars = _build_synthetic_multi_regime_dataset(n_records=114, alerts_per_session=3)
    search_space = opt.OptimizerSearchSpace(
        n_trials=20,
        seed=42,
        confirm_window_min_sec=10,
        confirm_window_max_sec=140,
    )
    falsif_cfg = opt.OosFalsificationConfig(
        min_oos_net_expectancy_bps=Decimal("5.0"),
        min_oos_profit_factor=Decimal("1.10"),
        max_oos_drawdown_bps=Decimal("500.0"),
        max_oos_degradation_ratio=Decimal("0.65"),
        require_beat_baseline=True,
    )
    assert falsif_cfg.min_oos_trades == 30
    assert falsif_cfg.min_consensus_oos_trades == 15
    assert falsif_cfg.min_oos_nyse_sessions == 20
    assert falsif_cfg.min_oos_coverage_ratio == Decimal("0.60")
    assert falsif_cfg.max_cpcv_pbo == 0.50
    assert falsif_cfg.allow_pbo_unavailable is False

    mlflow_uri = (tmp_path / "mlruns").as_uri()
    receipt = opt.optimize_alert_after_compounding(
        records,
        bars,
        n_folds=3,
        purge_gap_sec=3600,
        embargo_sec=60,
        search_space=search_space,
        falsification_config=falsif_cfg,
        mode="prewall_pit",
        mlflow_tracking_uri=mlflow_uri,
        generated_at_utc="2026-10-01T20:00:00Z",
    )

    assert receipt.schema_version == opt.OPTIMIZER_RECEIPT_SCHEMA
    assert receipt.paper_only is True
    assert receipt.order_eligible is False
    assert receipt.live_execution_enabled is False
    assert receipt.verdict == "ACCEPTED"
    assert receipt.accepted is True
    assert receipt.recommended_params is not None
    assert receipt.risk_kernel_sha256 == opt.EXPECTED_RISK_KERNEL_SHA256
    assert receipt.falsification.passed is True
    assert receipt.falsification.rejection_reasons == ()
    assert receipt.falsification.fold_cpcv_pbo is not None
    assert 0.0 <= receipt.falsification.fold_cpcv_pbo < falsif_cfg.max_cpcv_pbo
    assert receipt.oos_metrics.admitted_trades >= 30
    assert receipt.falsification.oos_nyse_sessions_observed >= 20
    assert receipt.oos_metrics.coverage_ratio >= Decimal("0.60")
    assert receipt.oos_metrics.monotonic_optuna_objective_bps is not None
    assert receipt.oos_metrics.monotonic_optuna_objective_bps > Decimal("0")
    assert receipt.consensus_oos_metrics.admitted_trades >= 15
    assert receipt.oos_metrics.net_profit_factor is not None
    assert receipt.oos_metrics.net_profit_factor >= Decimal("1.10")
    assert receipt.oos_metrics.max_drawdown_bps > Decimal("0")
    assert receipt.oos_metrics.net_expectancy_bps > receipt.baseline_oos_metrics.net_expectancy_bps
    assert receipt.falsification.expectancy_improvement_vs_baseline_bps > Decimal("0")
    assert receipt.mlflow_run is not None
    assert receipt.mlflow_run.order_eligible is False
    assert receipt.mlflow_run.live_execution_enabled is False
    # R2: consensus_oos_metrics must evaluate ONLY on unseen tail fold(s) after max train_end
    assert receipt.consensus_oos_metrics.total_records == receipt.fold_results[-1].val_records_count

    # Also verify prospective_paper mode (>= 2026-12-01) operates cleanly without wall conflict
    # while failing closed under default 20-session floor (only 12 Dec NYSE sessions <= Dec 16)!
    prosp_records, prosp_bars = _build_synthetic_multi_regime_dataset(
        n_records=48,
        base_start=datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
        end_date=date(2026, 12, 16),
        alerts_per_session=4,
    )
    prosp_default = opt.optimize_alert_after_compounding(
        prosp_records,
        prosp_bars,
        n_folds=2,
        search_space=opt.OptimizerSearchSpace(n_trials=10, seed=42),
        mode="prospective_paper",
        generated_at_utc="2026-12-16T22:00:00Z",
    )
    assert prosp_default.accepted is False
    assert "INSUFFICIENT_OOS_NYSE_SESSIONS" in prosp_default.falsification.rejection_reasons

    prosp_receipt = opt.optimize_alert_after_compounding(
        prosp_records,
        prosp_bars,
        n_folds=2,
        search_space=opt.OptimizerSearchSpace(n_trials=10, seed=42),
        falsification_config=opt.OosFalsificationConfig(
            min_oos_trades=8,
            min_consensus_oos_trades=4,
            min_oos_nyse_sessions=4,
            min_train_trades_per_fold=8,
            min_oos_net_expectancy_bps=Decimal("1.0"),
            max_oos_drawdown_bps=Decimal("600.0"),
            require_beat_baseline=False,
        ),
        mode="prospective_paper",
        generated_at_utc="2026-12-16T22:00:00Z",
    )
    assert prosp_receipt.accepted is True
    assert prosp_receipt.mode == "prospective_paper"
    assert prosp_receipt.order_eligible is False
    assert prosp_receipt.falsification.fold_cpcv_pbo is not None
    assert prosp_receipt.falsification.consensus_oos_passed is True
    assert prosp_receipt.search_space.n_trials == 10
    assert prosp_receipt.falsification_config.min_oos_trades == 8

    out_json = tmp_path / "calibration_receipt.json"
    write_info = opt.write_calibration_receipt_json(receipt, out_json)
    assert write_info["accepted"] is True
    assert write_info["order_eligible"] is False
    assert write_info["live_execution_enabled"] is False
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["paper_only"] is True
    assert loaded["order_eligible"] is False
    assert loaded["live_execution_enabled"] is False
    opt.WalkForwardCalibrationReceipt.model_validate(loaded)


def test_integration_with_alert_after_manifest_and_subminute_receipts() -> None:
    """Canonical post_alert_grader (#468) manifest + SubMinuteAlertReceipt quarantine."""
    base_ts = datetime(2026, 9, 10, 14, 30, tzinfo=UTC)
    alerts: list[pag.AlertRecordInput] = []
    bar_rows: list[dict[str, Any]] = []
    sub_receipts = []
    symbols = ("NVDA", "AMD", "AVGO", "TSLA")
    for idx, sym in enumerate(symbols):
        alert_ts = base_ts + timedelta(hours=idx)
        early_ts = alert_ts - timedelta(seconds=20)
        ts_ns = int(alert_ts.timestamp() * 1_000_000_000)
        alerts.append(
            pag.AlertRecordInput(
                alert_id=f"MAN_CASE_{idx}",
                symbol=sym,
                track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                side="LONG",
                alert_ts_ns=ts_ns,
                entry_price=Decimal("100.00"),
                chase_flagged=(sym == "AVGO"),
            )
        )
        q_state = "ONE_SIDED_BID_ONLY" if sym == "TSLA" else "TWO_SIDED_VALID"
        sub_receipts.append(
            build_subminute_alert_receipt(
                symbol=sym,
                side="BUY",
                alert_type="BAD_QUOTE" if sym == "TSLA" else "EARLY_IGNITION",
                bar_timeframe="5s",
                bar_close_utc=early_ts,
                emitted_at_utc=early_ts + timedelta(seconds=2),
                session_bucket="RTH",
                rvol_at_time=3.2,
                quote_book_state=q_state,
            )
        )
        for m in (1, 5, 15, 60):
            bar_ts_ns = int((alert_ts + timedelta(minutes=m)).timestamp() * 1_000_000_000)
            if sym == "AVGO":
                hi, lo, cl = 100.10, 97.50, 98.00
            else:
                hi, lo, cl = 103.50, 99.80, 102.00
            bar_rows.append(
                {
                    "symbol": sym,
                    "ts_ns": bar_ts_ns,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                }
            )

    manifest = pag.grade_post_alerts_duckdb(
        alerts,
        pl.DataFrame(bar_rows),
        mode="FIT_PREWALL",
    )
    playback = opt.build_playback_records_from_manifest(
        manifest,
        track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        subminute_receipts=sub_receipts,
    )
    # TSLA had ONE_SIDED_BID_ONLY subminute delivery -> must be quarantined!
    assert len(playback) == 3
    assert [r.symbol for r in playback] == ["NVDA", "AMD", "AVGO"]
    assert playback[2].chase_flagged is True
    assert playback[0].chase_flagged is False
    assert all(r.confirm_delay_sec == 20.0 for r in playback)
    assert all(r.order_eligible is False and r.live_execution_enabled is False for r in playback)

    df = opt.build_playback_cohort_frame(playback)
    assert isinstance(df, pl.DataFrame)
    assert df.height == 3
    assert df["order_eligible"].to_list() == [False, False, False]


def test_deterministic_seeded_reproducibility() -> None:
    records, bars = _build_synthetic_multi_regime_dataset(n_records=36)
    space = opt.OptimizerSearchSpace(n_trials=12, seed=77)
    cfg = opt.OosFalsificationConfig(
        min_oos_trades=10,
        min_consensus_oos_trades=4,
        min_oos_nyse_sessions=4,
        require_beat_baseline=False,
        allow_pbo_unavailable=True,
    )
    gen_ts = "2026-10-01T18:00:00Z"

    r1 = opt.optimize_alert_after_compounding(
        records,
        bars,
        n_folds=2,
        search_space=space,
        falsification_config=cfg,
        generated_at_utc=gen_ts,
    )
    r2 = opt.optimize_alert_after_compounding(
        records,
        bars,
        n_folds=2,
        search_space=space,
        falsification_config=cfg,
        generated_at_utc=gen_ts,
    )
    assert r1.model_dump(mode="json") == r2.model_dump(mode="json")


def test_fail_closed_lookahead_overlapping_unsorted_and_future_rejected() -> None:
    records, bars = _build_synthetic_multi_regime_dataset(n_records=30)

    # 1. Overlapping case_ids AND disjoint-id lookahead train-val splits rejected
    with pytest.raises(opt.CausalSplitViolationError, match="OVERLAPPING_CASES"):
        opt.validate_train_val_split(records[:15], records[10:20])
    with pytest.raises(opt.CausalSplitViolationError, match="LOOKAHEAD_SPLIT_VIOLATION"):
        opt.validate_train_val_split([*records[:8], records[20]], records[10:18])

    # 2. Purge gap violation (outcome window bleeds into validation window)
    t_rec = records[0]
    v_rec = opt.AlertAfterPlaybackRecord(
        case_id="TOO_CLOSE_VAL",
        event_id=t_rec.event_id,
        symbol=t_rec.symbol,
        side=t_rec.side,
        early_alert_ts_utc=t_rec.alert_after_ts_utc + timedelta(minutes=10),
        alert_after_ts_utc=t_rec.alert_after_ts_utc + timedelta(minutes=10),
        entry_price=t_rec.entry_price,
    )
    with pytest.raises(opt.CausalSplitViolationError, match="PURGE_GAP_VIOLATION"):
        opt.validate_train_val_split([t_rec], [v_rec], purge_gap_sec=3600)

    # 3. Overlapping explicit folds rejected
    t0 = datetime(2026, 8, 1, 14, 0, tzinfo=UTC)
    with pytest.raises((ValidationError, opt.CausalSplitViolationError), match="overlapping"):
        opt.CausalWalkForwardFold(
            fold_index=0,
            train_start_utc=t0,
            train_end_utc=t0 + timedelta(hours=2),
            purge_gap_sec=1800,
            val_start_utc=t0 + timedelta(hours=2, minutes=10),
            val_end_utc=t0 + timedelta(hours=4),
        )

    # 4. Overlapping folds AND unsorted folds rejected separately
    f0 = opt.CausalWalkForwardFold(
        fold_index=0,
        train_start_utc=t0 + timedelta(hours=1),
        train_end_utc=t0 + timedelta(hours=2),
        purge_gap_sec=600,
        val_start_utc=t0 + timedelta(hours=3),
        val_end_utc=t0 + timedelta(hours=4),
    )
    f1_overlapping = opt.CausalWalkForwardFold(
        fold_index=1,
        train_start_utc=t0 + timedelta(hours=1),
        train_end_utc=t0 + timedelta(hours=2),
        purge_gap_sec=600,
        val_start_utc=t0 + timedelta(hours=3, minutes=30),
        val_end_utc=t0 + timedelta(hours=5),
    )
    with pytest.raises(opt.CausalSplitViolationError, match="OVERLAPPING_FOLDS"):
        opt.validate_walk_forward_folds([f0, f1_overlapping])

    f1_unsorted_train = opt.CausalWalkForwardFold(
        fold_index=1,
        train_start_utc=t0,  # earlier than f0.train_start_utc!
        train_end_utc=t0 + timedelta(hours=2),
        purge_gap_sec=600,
        val_start_utc=t0 + timedelta(hours=4, minutes=30),
        val_end_utc=t0 + timedelta(hours=6),
    )
    with pytest.raises(opt.CausalSplitViolationError, match="UNSORTED_FOLDS"):
        opt.validate_walk_forward_folds([f0, f1_unsorted_train])

    # 5. Unsorted records and unsorted bars rejected
    with pytest.raises(opt.CausalSplitViolationError, match="UNSORTED_RECORDS"):
        opt.optimize_alert_after_compounding(
            [records[5], records[2], *records[6:]],
            bars,
            require_sorted=True,
        )
    with pytest.raises(opt.CausalSplitViolationError, match="UNSORTED_BARS"):
        opt.validate_temporal_causality(records, [bars[1], bars[0], *bars[2:]], require_sorted=True)

    # 6. Future timestamps beyond as_of_utc rejected
    early_cutoff = records[10].alert_after_ts_utc
    with pytest.raises(opt.CausalSplitViolationError, match="FUTURE_TIMESTAMP_VIOLATION"):
        opt.optimize_alert_after_compounding(
            records,
            bars,
            as_of_utc=early_cutoff,
        )

    # 7. Sealed holdout 2026-10-02..2026-10-15 rejected unconditionally
    holdout_ts = datetime(2026, 10, 8, 15, 0, tzinfo=UTC)
    holdout_rec = records[0].model_copy(
        update={
            "case_id": "HOLDOUT_TRAP",
            "early_alert_ts_utc": holdout_ts - timedelta(seconds=10),
            "alert_after_ts_utc": holdout_ts,
        }
    )
    with pytest.raises(opt.CausalSplitViolationError, match="SEALED_HOLDOUT_VIOLATION"):
        opt.validate_temporal_causality([holdout_rec], (), mode="prospective_paper")


def test_fail_closed_insufficient_oos_negative_expectancy_and_drawdown_breach(
    tmp_path: Path,
) -> None:
    # 1. Insufficient OOS samples rejected (using default institutional 30-trade / 20-session floor)
    records, bars = _build_synthetic_multi_regime_dataset(n_records=18)
    r_small = opt.optimize_alert_after_compounding(
        records,
        bars,
        n_folds=2,
        search_space=opt.OptimizerSearchSpace(n_trials=8, seed=11),
        falsification_config=opt.OosFalsificationConfig(),
    )
    assert r_small.accepted is False
    assert r_small.verdict == "REJECTED"
    assert r_small.recommended_params is None
    assert "INSUFFICIENT_OOS_TRADES" in r_small.falsification.rejection_reasons
    assert "INSUFFICIENT_OOS_NYSE_SESSIONS" in r_small.falsification.rejection_reasons
    with pytest.raises(opt.FalsificationRejectionError):
        opt.write_calibration_receipt_json(r_small, tmp_path / "should_not_write.json")
    assert not (tmp_path / "should_not_write.json").exists()

    # 2. Negative OOS expectancy + drawdown breach + IS->OOS degradation breach rejected
    adv_records, adv_bars = _build_synthetic_multi_regime_dataset(n_records=36, adverse_oos=True)
    with pytest.raises(opt.FalsificationRejectionError) as exc_info:
        opt.optimize_alert_after_compounding(
            adv_records,
            adv_bars,
            n_folds=3,
            search_space=opt.OptimizerSearchSpace(n_trials=10, seed=42),
            falsification_config=opt.OosFalsificationConfig(
                min_oos_trades=8,
                min_consensus_oos_trades=4,
                min_oos_nyse_sessions=4,
                min_oos_net_expectancy_bps=Decimal("1.0"),
                max_oos_drawdown_bps=Decimal("150.0"),
                max_oos_degradation_ratio=Decimal("0.50"),
                require_beat_baseline=False,
            ),
            raise_on_rejection=True,
        )
    msg = str(exc_info.value)
    assert "NON_POSITIVE_OOS_EXPECTANCY" in msg
    assert "NON_POSITIVE_OOS_MONOTONIC_OBJECTIVE" in msg
    assert "OOS_DRAWDOWN_BREACH" in msg
    assert "OOS_DEGRADATION_BOUND_BREACHED" in msg


def test_governance_safety_rule612_cap_and_risk_sha_immutability(tmp_path: Path) -> None:
    # 1. Non-paper / executable attempts fail closed
    rec_ts = datetime(2026, 9, 1, 15, 0, tzinfo=UTC)
    ev_id = compute_tv_alert_event_id(
        alert_type="TEST_SAFETY",
        symbol="NVDA",
        side="BUY",
        bar_timeframe="1m",
        bar_close_utc_ms=int(rec_ts.timestamp() * 1000),
        event_disposition="DIAGNOSTIC",
    )
    payload: dict[str, Any] = {
        "case_id": "SAFE_1",
        "event_id": ev_id,
        "symbol": "NVDA",
        "side": "LONG",
        "early_alert_ts_utc": rec_ts - timedelta(seconds=10),
        "alert_after_ts_utc": rec_ts,
        "entry_price": Decimal("100.00"),
    }
    with pytest.raises(ValidationError):
        opt.AlertAfterPlaybackRecord.model_validate({**payload, "order_eligible": True})
    with pytest.raises(ValidationError):
        opt.AlertAfterPlaybackRecord.model_validate({**payload, "live_execution_enabled": True})
    with pytest.raises(ValidationError):
        opt.AlertAfterPlaybackRecord.model_validate({**payload, "paper_only": False})

    # 2. Remote/HTTP MLflow tracking URI refused (zero network egress)
    records, bars = _build_synthetic_multi_regime_dataset(n_records=24)
    with pytest.raises(opt.GovernanceSafetyError, match="Network/remote"):
        opt.optimize_alert_after_compounding(
            records,
            bars,
            n_folds=2,
            search_space=opt.OptimizerSearchSpace(n_trials=6, seed=5),
            falsification_config=opt.OosFalsificationConfig(
                min_oos_trades=4,
                min_consensus_oos_trades=2,
                min_oos_nyse_sessions=2,
                require_beat_baseline=False,
            ),
            mlflow_tracking_uri="http://127.0.0.1:15000",
        )

    # 3. Rule-612 2.00% stop cap and sub-dollar tick clamping enforced
    sub_dollar_rec = opt.AlertAfterPlaybackRecord(
        case_id="SUB_DOLLAR",
        event_id=ev_id,
        symbol="PENNY",
        side="LONG",
        early_alert_ts_utc=rec_ts - timedelta(seconds=5),
        alert_after_ts_utc=rec_ts,
        entry_price=Decimal("0.8500"),
        rule612_stop_price=Decimal("0.7000"),  # requests > 17% stop; MUST clamp to <= 2.00%!
        natr_pct=Decimal("0.0150"),
    )
    sim_bars = [
        opt.AlertBarSnapshot(
            symbol="PENNY",
            bar_ts_utc=rec_ts + timedelta(minutes=5),
            bar_interval_sec=60,
            open=Decimal("0.8500"),
            high=Decimal("0.8650"),
            low=Decimal("0.8200"),
            close=Decimal("0.8250"),
        )
    ]
    res = opt.simulate_record_with_tiered_params(
        sub_dollar_rec,
        sim_bars,
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=rec_ts + timedelta(hours=1),
    )
    assert res is not None
    assert (sub_dollar_rec.entry_price - res.initial_stop_price) / sub_dollar_rec.entry_price <= (
        _risk.MAX_STOP_LOSS_PCT
    )
    assert res.initial_stop_price >= Decimal("0.8330")

    # 4. risk.py SHA-256 immutability verification & negative control
    verified_sha = opt.verify_risk_kernel_sha256()
    assert verified_sha == opt.EXPECTED_RISK_KERNEL_SHA256
    real_risk_sha = hashlib.sha256(Path(_risk.__file__).read_bytes()).hexdigest()
    assert real_risk_sha == opt.EXPECTED_RISK_KERNEL_SHA256

    tampered = tmp_path / "risk_tampered.py"
    tampered.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(opt.RiskKernelImmutabilityError, match="SHA-256 mismatch"):
        opt.verify_risk_kernel_sha256(tampered)


def test_p1_reproducers_bounds_consensus_pbo_and_future_clocks(tmp_path: Path) -> None:
    # P1-1: bar_open_ts_utc / bar_interval_sec prevents pre-entry bar leakage
    rec_ts = datetime(2026, 9, 5, 14, 30, 30, tzinfo=UTC)
    ev_id = compute_tv_alert_event_id(
        alert_type="P1_BAR_BOUND",
        symbol="NVDA",
        side="BUY",
        bar_timeframe="1m",
        bar_close_utc_ms=int(rec_ts.timestamp() * 1000),
        event_disposition="DIAGNOSTIC",
    )
    rec = opt.AlertAfterPlaybackRecord(
        case_id="P1_BAR_BOUND",
        event_id=ev_id,
        symbol="NVDA",
        side="LONG",
        early_alert_ts_utc=rec_ts - timedelta(seconds=10),
        alert_after_ts_utc=rec_ts,
        entry_price=Decimal("100.00"),
    )
    # Bar 1 spans 14:30:00..14:31:00 -> overlaps pre-entry [14:30:00, 14:30:30)! Must be excluded!
    pre_overlap_bar = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_open_ts_utc=datetime(2026, 9, 5, 14, 30, 0, tzinfo=UTC),
        bar_ts_utc=datetime(2026, 9, 5, 14, 31, 0, tzinfo=UTC),
        bar_interval_sec=60,
        open=Decimal("99.50"),
        high=Decimal("105.00"),
        low=Decimal("97.00"),
        close=Decimal("104.00"),
    )
    post_bar = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_ts_utc=datetime(2026, 9, 5, 14, 32, 0, tzinfo=UTC),
        bar_interval_sec=60,
        open=Decimal("100.20"),
        high=Decimal("101.00"),
        low=Decimal("99.90"),
        close=Decimal("100.80"),
    )
    sim_res = opt.simulate_record_with_tiered_params(
        rec,
        [pre_overlap_bar, post_bar],
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=datetime(2026, 9, 5, 15, 0, tzinfo=UTC),
    )
    assert sim_res is not None
    assert sim_res.exit_ts_utc == post_bar.bar_ts_utc
    assert sim_res.exit_price == Decimal("100.80")

    # P1-2: extreme lower-bound _params_from_raw_map must never raise ValidationError
    extreme_params = opt._params_from_raw_map(
        {
            "early_to_after_confirm_window_sec": 10,
            "lossless_be_arm_r": 0.35,
            "tier1_tp_delta": 0.15,
            "tier1_partial_fraction": 0.15,
            "tier2_trail_natr_mult": 2.80,
            "tier3_arm_delta": 0.60,
            "tier3_natr_ratio": 0.85,
        },
        opt.OptimizerSearchSpace(tier2_natr_mult_bounds=(0.30, 2.90)),
    )
    assert extreme_params.tier3_arm_r >= Decimal("1.50")
    assert extreme_params.tier3_trail_natr_mult <= Decimal("2.00")

    # P1-3: exact 3-tuple reproducer for _aggregate_consensus_params must not crash
    fold_p1 = opt.TieredLosslessTrailingParams(
        lossless_be_arm_r=Decimal("0.3500"),
        tier1_partial_tp_r=Decimal("0.5500"),
        tier3_arm_r=Decimal("1.5000"),
    )
    fold_p2 = opt.TieredLosslessTrailingParams(
        lossless_be_arm_r=Decimal("0.4500"),
        tier1_partial_tp_r=Decimal("1.2500"),
        tier3_arm_r=Decimal("1.5000"),
    )
    fold_p3 = opt.TieredLosslessTrailingParams(
        lossless_be_arm_r=Decimal("0.9000"),
        tier1_partial_tp_r=Decimal("1.1000"),
        tier3_arm_r=Decimal("1.5000"),
    )
    consensus = opt._aggregate_consensus_params([fold_p1, fold_p2, fold_p3])
    assert consensus.tier3_arm_r >= Decimal("1.5000")
    assert consensus.tier3_arm_r > consensus.tier1_partial_tp_r

    # P1-4 & P1-5: allow_pbo_unavailable=False and strict min_train_trades_per_fold fail closed
    small_recs, small_bars = _build_synthetic_multi_regime_dataset(n_records=18)
    r_pbo_missing = opt.optimize_alert_after_compounding(
        small_recs,
        small_bars,
        n_folds=2,
        search_space=opt.OptimizerSearchSpace(n_trials=8, seed=11),
        falsification_config=opt.OosFalsificationConfig(
            min_oos_trades=2,
            min_train_trades_per_fold=10,
            require_beat_baseline=False,
            allow_pbo_unavailable=False,
        ),
    )
    assert r_pbo_missing.accepted is False
    assert "CPCV_PBO_UNAVAILABLE" in r_pbo_missing.falsification.rejection_reasons
    assert "INSUFFICIENT_TRAIN_TRADES_IN_FOLD" in r_pbo_missing.falsification.rejection_reasons

    # P1-6 & P1-7: receipt consistency, tampered risk SHA, and full provenance hashes
    full_recs, full_bars = _build_synthetic_multi_regime_dataset(n_records=114)
    r_base = opt.optimize_alert_after_compounding(
        full_recs,
        full_bars,
        n_folds=3,
        search_space=opt.OptimizerSearchSpace(n_trials=12, seed=42),
        falsification_config=opt.OosFalsificationConfig(
            require_beat_baseline=True,
        ),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert r_base.accepted is True
    with pytest.raises((ValidationError, opt.RiskKernelImmutabilityError)):
        opt.WalkForwardCalibrationReceipt.model_validate(
            {**r_base.model_dump(mode="json"), "risk_kernel_sha256": "0" * 64}
        )
    with pytest.raises(ValidationError):
        opt.WalkForwardCalibrationReceipt.model_validate(
            {**r_base.model_dump(mode="json"), "accepted": False}
        )
    r_diff_cost = opt.optimize_alert_after_compounding(
        [
            full_recs[0].model_copy(update={"cost_bps_per_side": Decimal("12.00")}),
            *full_recs[1:],
        ],
        full_bars,
        n_folds=3,
        search_space=opt.OptimizerSearchSpace(n_trials=12, seed=42),
        falsification_config=opt.OosFalsificationConfig(
            require_beat_baseline=True,
        ),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert r_diff_cost.input_records_sha256 != r_base.input_records_sha256

    # P1-8: future as_of_utc > generated_at_utc and data > generated_at_utc rejected
    with pytest.raises(opt.CausalSplitViolationError, match="FUTURE_TIMESTAMP_VIOLATION"):
        opt.optimize_alert_after_compounding(
            full_recs,
            full_bars,
            as_of_utc="2026-10-01T21:00:00Z",
            generated_at_utc="2026-10-01T20:00:00Z",
        )
    with pytest.raises(opt.CausalSplitViolationError, match="FUTURE_TIMESTAMP_VIOLATION"):
        opt.optimize_alert_after_compounding(
            full_recs,
            full_bars,
            generated_at_utc="2026-07-02T00:00:00Z",
        )

    # P1-9: existing MLflow experiment with external artifact_location fails closed
    from mlflow import MlflowClient

    ml_dir = tmp_path / "ml_root"
    ml_dir.mkdir(parents=True, exist_ok=True)
    ext_art = (tmp_path / "external_art").as_uri()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        client = MlflowClient(tracking_uri=ml_dir.as_uri())
        client.create_experiment("hijacked-exp", artifact_location=ext_art)
    with pytest.raises(opt.GovernanceSafetyError, match="escapes local tracking root"):
        opt.optimize_alert_after_compounding(
            full_recs,
            full_bars,
            n_folds=3,
            search_space=opt.OptimizerSearchSpace(n_trials=12, seed=42),
            falsification_config=opt.OosFalsificationConfig(),
            mlflow_tracking_uri=ml_dir.as_uri(),
            mlflow_experiment_name="hijacked-exp",
            generated_at_utc="2026-10-01T20:00:00Z",
        )


def test_p2_short_side_stop_first_ordering_and_wrong_side_stop() -> None:
    rec_ts = datetime(2026, 9, 8, 15, 0, tzinfo=UTC)
    ev_id = compute_tv_alert_event_id(
        alert_type="SHORT_STOP_FIRST",
        symbol="TSLA",
        side="SELL",
        bar_timeframe="1m",
        bar_close_utc_ms=int(rec_ts.timestamp() * 1000),
        event_disposition="DIAGNOSTIC",
    )
    # Wrong-side stop for SHORT (stop < entry) must fail closed
    with pytest.raises(ValidationError, match="wrong-side"):
        opt.AlertAfterPlaybackRecord(
            case_id="BAD_SHORT_STOP",
            event_id=ev_id,
            symbol="TSLA",
            side="SHORT",
            early_alert_ts_utc=rec_ts - timedelta(seconds=5),
            alert_after_ts_utc=rec_ts,
            entry_price=Decimal("200.00"),
            rule612_stop_price=Decimal("195.00"),
        )

    # SHORT stop-first ordering: bar hits initial stop (high >= 204.00) AND reaches partial TP
    # (low <= 194.00) in the same bar -> MUST exit at INITIAL_STOP without banking partial TP!
    short_rec = opt.AlertAfterPlaybackRecord(
        case_id="SHORT_SIM_1",
        event_id=ev_id,
        symbol="TSLA",
        side="SHORT",
        early_alert_ts_utc=rec_ts - timedelta(seconds=5),
        alert_after_ts_utc=rec_ts,
        entry_price=Decimal("200.00"),
        natr_pct=Decimal("0.0150"),
    )
    wick_bar = opt.AlertBarSnapshot(
        symbol="TSLA",
        bar_ts_utc=rec_ts + timedelta(minutes=1),
        bar_interval_sec=60,
        open=Decimal("200.50"),
        high=Decimal("204.50"),
        low=Decimal("193.00"),
        close=Decimal("195.00"),
    )
    res = opt.simulate_record_with_tiered_params(
        short_rec,
        [wick_bar],
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=rec_ts + timedelta(hours=1),
    )
    assert res is not None
    assert res.exit_reason == "INITIAL_STOP"
    assert res.tier1_partial_taken is False
    assert res.lossless_be_armed is False
    assert res.max_tier_reached == 0
    assert res.exit_price == Decimal("204.00")
    assert res.net_return_bps < Decimal("0")


def test_r1_to_r4_fail_closed_bar_bounds_partial_pbo_and_receipt_keys(tmp_path: Path) -> None:
    # R1: bar without open bound or interval fails closed (no silent fallback)
    rec_ts = datetime(2026, 9, 8, 15, 0, tzinfo=UTC)
    ev_id = compute_tv_alert_event_id(
        alert_type="MISSING_BOUND",
        symbol="NVDA",
        side="BUY",
        bar_timeframe="1m",
        bar_close_utc_ms=int(rec_ts.timestamp() * 1000),
        event_disposition="DIAGNOSTIC",
    )
    rec = opt.AlertAfterPlaybackRecord(
        case_id="MISSING_BOUND_1",
        event_id=ev_id,
        symbol="NVDA",
        side="LONG",
        early_alert_ts_utc=rec_ts - timedelta(seconds=5),
        alert_after_ts_utc=rec_ts,
        entry_price=Decimal("100.00"),
    )
    unbounded_bar = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_ts_utc=rec_ts + timedelta(minutes=1),
        open=Decimal("100.20"),
        high=Decimal("101.00"),
        low=Decimal("99.80"),
        close=Decimal("100.50"),
    )
    assert unbounded_bar.effective_open_ts_utc is None
    with pytest.raises(opt.CausalSplitViolationError, match="MISSING_BAR_OPEN_BOUND"):
        opt.simulate_record_with_tiered_params(
            rec,
            [unbounded_bar],
            opt.DEFAULT_STATIC_TRAILING_PARAMS,
            observation_cutoff_utc=rec_ts + timedelta(hours=1),
        )
    with pytest.raises(opt.CausalSplitViolationError, match="MISSING_BAR_OPEN_BOUND"):
        opt.validate_temporal_causality([rec], [unbounded_bar])

    # R1: explicit 5m bar_open_ts_utc with bar_interval_sec omitted works cleanly without
    # guessing 60s, while blocking pre-entry 5m bars
    five_min_overlap = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_open_ts_utc=rec_ts - timedelta(minutes=2),
        bar_ts_utc=rec_ts + timedelta(minutes=3),
        open=Decimal("99.50"),
        high=Decimal("105.00"),
        low=Decimal("97.00"),
        close=Decimal("104.00"),
    )
    five_min_causal = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_open_ts_utc=rec_ts + timedelta(minutes=3),
        bar_ts_utc=rec_ts + timedelta(minutes=8),
        open=Decimal("100.10"),
        high=Decimal("101.20"),
        low=Decimal("99.90"),
        close=Decimal("100.90"),
    )
    five_min_res = opt.simulate_record_with_tiered_params(
        rec,
        [five_min_overlap, five_min_causal],
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=rec_ts + timedelta(hours=1),
    )
    assert five_min_res is not None
    assert five_min_res.exit_ts_utc == five_min_causal.bar_ts_utc
    assert five_min_res.exit_price == Decimal("100.90")

    # R1: from_existing_bar preserves explicit default_bar_interval_sec when supplied, and leaves
    # None when omitted (decoupled duck-typed bar without legacy AlertAfterBar import)
    raw_after_bar = _DuckBar(
        symbol="NVDA",
        bar_ts_utc=rec_ts + timedelta(minutes=2),
        close=Decimal("101.00"),
    )
    assert opt.AlertBarSnapshot.from_existing_bar(raw_after_bar).effective_open_ts_utc is None
    adapted = opt.AlertBarSnapshot.from_existing_bar(
        raw_after_bar,
        default_bar_interval_sec=60,
    )
    assert adapted.bar_interval_sec == 60
    assert adapted.effective_open_ts_utc == rec_ts + timedelta(minutes=1)

    # R3: partial-fold missing PBO (fold 0 has < 16 train recs while fold 1 has >= 16)
    # must report fold_cpcv_pbo=None and reject with CPCV_PBO_UNAVAILABLE!
    partial_recs, partial_bars = _build_synthetic_multi_regime_dataset(n_records=30)
    r_partial_pbo = opt.optimize_alert_after_compounding(
        partial_recs,
        partial_bars,
        n_folds=2,
        search_space=opt.OptimizerSearchSpace(n_trials=10, seed=42),
        falsification_config=opt.OosFalsificationConfig(
            min_oos_trades=4,
            min_consensus_oos_trades=2,
            min_oos_nyse_sessions=2,
            min_train_trades_per_fold=4,
            require_beat_baseline=False,
            allow_pbo_unavailable=False,
        ),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert r_partial_pbo.fold_results[0].train_records_count < 16
    assert r_partial_pbo.fold_results[1].train_records_count >= 16
    assert r_partial_pbo.falsification.fold_cpcv_pbo is None
    assert r_partial_pbo.accepted is False
    assert "CPCV_PBO_UNAVAILABLE" in r_partial_pbo.falsification.rejection_reasons

    # P2: empty falsification checks map fails receipt consistency validation
    doc = r_partial_pbo.model_dump(mode="json")
    doc["falsification"]["checks"] = {}
    with pytest.raises(ValidationError, match="checks keys mismatch"):
        opt.WalkForwardCalibrationReceipt.model_validate(doc)

    # R4: telemetry remains disabled after MLflow URI validation / logging
    import os

    ml_uri = (tmp_path / "ml_r4").as_uri()
    resolved, _ = opt._validate_offline_file_mlflow_uri(ml_uri)
    assert resolved.startswith("file://")
    assert os.environ.get("MLFLOW_DISABLE_TELEMETRY") == "true"
    assert os.environ.get("DO_NOT_TRACK") == "true"


def test_w48c_hardening_canonical_post_alert_grader_and_fail_closed_gates() -> None:
    """Verify W48C legacy decoupling, 30/20/60% floors, consensus loophole closure & PBO guards."""
    # 1. AST proof: zero retiring legacy imports, canonical post_alert_grader wired
    opt_src = Path(opt.__file__).read_text(encoding="utf-8")
    tree = ast.parse(opt_src)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert "tier0_sota.live.alert_after_manifest" not in imported_modules
    assert "tier0_sota.live.sip_outcome_grader" not in imported_modules
    assert "tier0_sota.tv.post_alert_grader" in imported_modules

    # 2. Strict bool / NaN / Inf / non-positive validation on OosFalsificationConfig
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_trades=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_nyse_sessions=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(max_cpcv_pbo=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(max_cpcv_pbo=float("nan"))
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(max_cpcv_pbo=float("inf"))
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_net_expectancy_bps=Decimal("0"))
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_coverage_ratio=Decimal("0"))
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_coverage_ratio=Decimal("1.01"))

    # 3. Close sub-floor 4 consensus loophole: 6 folds with >= 30 pooled OOS trades but only ~7
    # unseen-tail trades MUST fail CONSENSUS_PARAMS_FAILED_OOS_GATES under default floor (15)!
    many_fold_recs, many_fold_bars = _build_synthetic_multi_regime_dataset(
        n_records=96, alerts_per_session=3
    )
    r_subfloor_cons = opt.optimize_alert_after_compounding(
        many_fold_recs,
        many_fold_bars,
        n_folds=6,
        search_space=opt.OptimizerSearchSpace(n_trials=10, seed=42),
        falsification_config=opt.OosFalsificationConfig(require_beat_baseline=False),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert r_subfloor_cons.oos_metrics.admitted_trades >= 30
    assert r_subfloor_cons.consensus_oos_metrics.admitted_trades < 15
    assert r_subfloor_cons.accepted is False
    assert r_subfloor_cons.falsification.consensus_oos_passed is False
    assert "CONSENSUS_PARAMS_FAILED_OOS_GATES" in r_subfloor_cons.falsification.rejection_reasons

    # 4. NYSE session floor: >= 30 OOS trades concentrated into only 5 NYSE sessions MUST fail!
    dense_recs, dense_bars = _build_synthetic_multi_regime_dataset(
        n_records=90,
        base_start=datetime(2026, 9, 14, 14, 0, tzinfo=UTC),
        end_date=date(2026, 9, 25),
        alerts_per_session=10,
    )
    r_low_sessions = opt.optimize_alert_after_compounding(
        dense_recs,
        dense_bars,
        n_folds=2,
        purge_gap_sec=3600,
        search_space=opt.OptimizerSearchSpace(n_trials=8, seed=42),
        falsification_config=opt.OosFalsificationConfig(require_beat_baseline=False),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert r_low_sessions.falsification.oos_nyse_sessions_observed < 20
    assert r_low_sessions.accepted is False
    assert "INSUFFICIENT_OOS_NYSE_SESSIONS" in r_low_sessions.falsification.rejection_reasons

    # 5. Hard >= 60% mature coverage gate: 50% stale confirmations MUST fail coverage!
    half_stale_recs, half_stale_bars = _build_synthetic_multi_regime_dataset(
        n_records=114,
        alerts_per_session=3,
        stale_mod=2,
    )
    r_low_cov = opt.optimize_alert_after_compounding(
        half_stale_recs,
        half_stale_bars,
        n_folds=3,
        search_space=opt.OptimizerSearchSpace(
            n_trials=12, seed=42, confirm_window_min_sec=10, confirm_window_max_sec=60
        ),
        falsification_config=opt.OosFalsificationConfig(require_beat_baseline=False),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert r_low_cov.oos_metrics.coverage_ratio < Decimal("0.60")
    assert r_low_cov.accepted is False
    assert "LOW_OOS_MATURE_COVERAGE" in r_low_cov.falsification.rejection_reasons

    # 6. Adversarial PBO & monotonic chase-trap objective checks on _evaluate_oos_falsification
    base_metrics = r_subfloor_cons.baseline_oos_metrics
    high_trap_cohort = opt.CohortEvaluationMetrics(
        total_records=40,
        admitted_trades=36,
        coverage_ratio=Decimal("0.9000"),
        rejected_stale_confirmations=4,
        quarantined_rejected=0,
        ungraded_no_bars=0,
        win_count=10,
        loss_count=26,
        win_rate=Decimal("0.2778"),
        gross_expectancy_bps=Decimal("18.0000"),
        total_cost_mean_bps=Decimal("8.0000"),
        net_expectancy_bps=Decimal("10.0000"),
        net_total_pnl_bps=Decimal("360.0000"),
        chase_trap_count=25,
        chase_trap_rate=Decimal("0.6944"),
        monotonic_optuna_objective_bps=Decimal(
            str(pag.compute_monotonic_optuna_objective_bps(10.0, 0.6944))
        ),
        net_profit_factor=Decimal("1.2000"),
        all_winning_no_loss=False,
        max_drawdown_bps=Decimal("100.0000"),
        sharpe_like_ratio=0.5,
        lossless_be_armed_count=10,
        tier1_partial_count=8,
        tier3_reached_count=2,
    )
    assert high_trap_cohort.monotonic_optuna_objective_bps is not None
    assert high_trap_cohort.monotonic_optuna_objective_bps < Decimal("0")

    for bad_pbo in (False, True, float("nan"), float("inf"), -0.01, 0.50, 0.75, 1.2):
        rep_bad = opt._evaluate_oos_falsification(
            fold_results=r_subfloor_cons.fold_results,
            oos_metrics=high_trap_cohort,
            consensus_oos_metrics=high_trap_cohort,
            baseline_consensus_oos_metrics=base_metrics,
            baseline_oos_metrics=base_metrics,
            oos_trades=(),
            consensus_oos_trades=(),
            config=opt.OosFalsificationConfig(allow_pbo_unavailable=True),
            n_trials_per_fold=10,
            fold_cpcv_pbo=bad_pbo,
            consensus_unseen_folds=1,
        )
        assert rep_bad.passed is False
        assert rep_bad.checks["positive_oos_expectancy"] is True
        assert rep_bad.checks["positive_oos_monotonic_objective"] is False
        assert "NON_POSITIVE_OOS_MONOTONIC_OBJECTIVE" in rep_bad.rejection_reasons
        assert rep_bad.checks["cpcv_pbo_credible"] is False
        if isinstance(bad_pbo, bool) or not (
            isinstance(bad_pbo, float) and bad_pbo >= 0.0 and bad_pbo <= 1.0
        ):
            assert rep_bad.checks["cpcv_pbo_available"] is False
            assert "CPCV_PBO_UNAVAILABLE" in rep_bad.rejection_reasons
        else:
            assert "CPCV_PBO_OVERFIT_RISK" in rep_bad.rejection_reasons

    # 7. End-to-end canonical grade_post_alerts_duckdb -> optimize_from_post_alert_manifest ->
    #    build_compounding_tuner_payload:
    #    (a) Untrailed-negative manifest fails closed via canonical tuner_payload even if WFO passes
    #    (b) Genuine positive-trend FIT_PREWALL manifest authorizes joint promotion!
    #    (c) LIVE_RECORD_SHADOW fails closed with NON_FIT_MODE!
    neg_untrailed_recs, neg_untrailed_bars = _build_synthetic_multi_regime_dataset(
        n_records=114, alerts_per_session=3, positive_final_close=False
    )
    neg_manifest = pag.grade_post_alerts_duckdb(
        [
            pag.AlertRecordInput(
                alert_id=r.case_id,
                symbol=r.symbol,
                track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                side=r.side,
                alert_ts_ns=int(r.alert_after_ts_utc.timestamp() * 1_000_000_000),
                entry_price=r.entry_price,
                chase_flagged=r.chase_flagged,
            )
            for r in neg_untrailed_recs
        ],
        pl.DataFrame(
            [
                {
                    "symbol": b.symbol,
                    "ts_ns": int(b.bar_ts_utc.timestamp() * 1_000_000_000),
                    "high": float(b.eff_high),
                    "low": float(b.eff_low),
                    "close": float(b.close),
                }
                for b in neg_untrailed_bars
            ]
        ),
        mode="FIT_PREWALL",
    )
    joint_untrailed_neg = opt.optimize_from_post_alert_manifest(
        neg_manifest,
        neg_untrailed_bars,
        track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        subminute_receipts=[
            build_subminute_alert_receipt(
                symbol=r.symbol,
                side="BUY" if r.side == "LONG" else "SELL",
                alert_type="EARLY_IGNITION",
                bar_timeframe="5s",
                bar_close_utc=r.early_alert_ts_utc,
                emitted_at_utc=r.early_alert_ts_utc + timedelta(seconds=1),
                session_bucket="RTH",
                rvol_at_time=3.5,
                quote_book_state="TWO_SIDED_VALID",
            )
            for r in neg_untrailed_recs
        ],
        n_folds=3,
        search_space=opt.OptimizerSearchSpace(
            n_trials=16, seed=42, confirm_window_min_sec=10, confirm_window_max_sec=140
        ),
        falsification_config=opt.OosFalsificationConfig(require_beat_baseline=True),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert joint_untrailed_neg.calibration_receipt.accepted is True
    assert joint_untrailed_neg.promotion_authorized is False
    assert "NON_POSITIVE_MEAN_NET_BPS" in joint_untrailed_neg.promotion_refusal_reasons

    e2e_recs, e2e_bars = _build_synthetic_multi_regime_dataset(
        n_records=114, alerts_per_session=3, stale_mod=5, positive_final_close=True
    )
    pag_alerts = [
        pag.AlertRecordInput(
            alert_id=r.case_id,
            symbol=r.symbol,
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            side=r.side,
            alert_ts_ns=int(r.alert_after_ts_utc.timestamp() * 1_000_000_000),
            entry_price=r.entry_price,
            chase_flagged=r.chase_flagged,
        )
        for r in e2e_recs
    ]
    pag_bars_df = pl.DataFrame(
        [
            {
                "symbol": b.symbol,
                "ts_ns": int(b.bar_ts_utc.timestamp() * 1_000_000_000),
                "high": float(b.eff_high),
                "low": float(b.eff_low),
                "close": float(b.close),
            }
            for b in e2e_bars
        ]
    )
    pag_manifest = pag.grade_post_alerts_duckdb(pag_alerts, pag_bars_df, mode="FIT_PREWALL")
    sub_receipts_e2e = [
        build_subminute_alert_receipt(
            symbol=r.symbol,
            side="BUY" if r.side == "LONG" else "SELL",
            alert_type="EARLY_IGNITION",
            bar_timeframe="5s",
            bar_close_utc=r.early_alert_ts_utc,
            emitted_at_utc=r.early_alert_ts_utc + timedelta(seconds=1),
            session_bucket="RTH",
            rvol_at_time=3.5,
            quote_book_state="TWO_SIDED_VALID",
        )
        for r in e2e_recs
    ]
    joint_fit = opt.optimize_from_post_alert_manifest(
        pag_manifest,
        e2e_bars,
        track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        subminute_receipts=sub_receipts_e2e,
        n_folds=3,
        search_space=opt.OptimizerSearchSpace(
            n_trials=16, seed=42, confirm_window_min_sec=10, confirm_window_max_sec=140
        ),
        falsification_config=opt.OosFalsificationConfig(require_beat_baseline=True),
        generated_at_utc="2026-10-01T20:00:00Z",
    )
    assert joint_fit.paper_only is True
    assert joint_fit.order_eligible is False
    assert joint_fit.calibration_receipt.accepted is True
    assert joint_fit.tuner_payload.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].promotion_authorized
    assert joint_fit.promotion_authorized is True
    assert joint_fit.promotion_refusal_reasons == ()

    # LIVE_RECORD_SHADOW mode MUST fail closed on canonical build_compounding_tuner_payload!
    shadow_recs, shadow_bars = _build_synthetic_multi_regime_dataset(
        n_records=36,
        base_start=datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
        end_date=date(2026, 12, 16),
        alerts_per_session=3,
    )
    shadow_alerts = [
        pag.AlertRecordInput(
            alert_id=r.case_id,
            symbol=r.symbol,
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            side=r.side,
            alert_ts_ns=int(r.alert_after_ts_utc.timestamp() * 1_000_000_000),
            entry_price=r.entry_price,
        )
        for r in shadow_recs
    ]
    shadow_bars_df = pl.DataFrame(
        [
            {
                "symbol": b.symbol,
                "ts_ns": int(b.bar_ts_utc.timestamp() * 1_000_000_000),
                "high": float(b.eff_high),
                "low": float(b.eff_low),
                "close": float(b.close),
            }
            for b in shadow_bars
        ]
    )
    shadow_manifest = pag.grade_post_alerts_duckdb(
        shadow_alerts, shadow_bars_df, mode="LIVE_RECORD_SHADOW"
    )
    joint_shadow = opt.optimize_from_post_alert_manifest(
        shadow_manifest,
        shadow_bars,
        track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        n_folds=2,
        search_space=opt.OptimizerSearchSpace(n_trials=8, seed=42),
        falsification_config=opt.OosFalsificationConfig(
            min_oos_trades=8,
            min_consensus_oos_trades=4,
            min_oos_nyse_sessions=4,
            require_beat_baseline=False,
        ),
        generated_at_utc="2026-12-16T22:00:00Z",
    )
    assert joint_shadow.promotion_authorized is False
    assert "NON_FIT_MODE" in joint_shadow.promotion_refusal_reasons
