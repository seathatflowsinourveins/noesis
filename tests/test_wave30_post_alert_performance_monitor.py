"""Wave 30/31 tests for the Post-Alert Performance Monitor & Early-Meta-Trend Grading Engine."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import duckdb
import polars as pl
import pytest

from tier0_sota.tv import post_alert_performance_monitor as pam
from tier0_sota.tv.post_alert_performance_monitor import (
    DEFAULT_FORWARD_SNAPSHOTS_FILENAME,
    DEFAULT_MIN_OPTUNA_USABLE_ALERTS,
    EXPECTED_RISK_KERNEL_SHA256,
    FORWARD_SNAPSHOT_RECORD_SCHEMA,
    HOLDOUT_ROWS_OPENED,
    LIVE_EXECUTION_ENABLED,
    MAC_BROKER_PORTS,
    ORDER_ELIGIBLE,
    PAPER_ONLY,
    SCHEMA_VERSION,
    SEMI_AUTO_CONFIRMED,
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    AlertEventRecord,
    AlertSide,
    CausalGuardViolationError,
    ForwardPriceSnapshot,
    HoldoutLeakageError,
    RiskKernelImmutabilityError,
    append_forward_snapshot_records,
    build_post_alert_performance_manifest,
    classify_track,
    compute_manifest_sha256,
    load_forward_snapshots_file,
    main,
    run_monitor_from_manifest_dir,
    verify_manifest_sha256,
    verify_risk_kernel_sha256,
)

BASE_TS = datetime(2026, 12, 16, 14, 30, 0, tzinfo=UTC)
FIXED_GENERATED_AT = datetime(2026, 12, 16, 16, 0, 0, tzinfo=UTC)
FIT_GENERATED_AT = datetime(2026, 10, 1, 20, 0, 0, tzinfo=UTC)

# 25 real NYSE RTH trading sessions strictly <= 2026-10-01 (Labor Day 2026-09-07 skipped)
_FIT_NYSE_SESSION_DATES: tuple[tuple[int, int, int], ...] = (
    (2026, 8, 3),
    (2026, 8, 4),
    (2026, 8, 5),
    (2026, 8, 6),
    (2026, 8, 7),
    (2026, 8, 10),
    (2026, 8, 11),
    (2026, 8, 12),
    (2026, 8, 13),
    (2026, 8, 14),
    (2026, 8, 17),
    (2026, 8, 18),
    (2026, 8, 19),
    (2026, 8, 20),
    (2026, 8, 21),
    (2026, 8, 24),
    (2026, 8, 25),
    (2026, 8, 26),
    (2026, 8, 27),
    (2026, 8, 28),
    (2026, 8, 31),
    (2026, 9, 1),
    (2026, 9, 2),
    (2026, 9, 3),
    (2026, 9, 4),
)


def _fit_session_ts(idx: int, *, session_count: int = 20) -> datetime:
    y, m, d = _FIT_NYSE_SESSION_DATES[idx % session_count]
    return datetime(y, m, d, 14, 30, 0, tzinfo=UTC) + timedelta(seconds=(idx // session_count) * 10)


def _alert(
    *,
    alert_id: str,
    symbol: str,
    side: AlertSide | None = "LONG",
    alert_ts_utc: datetime = BASE_TS,
    entry_price: Decimal | None = Decimal("100.00"),
    stop_price: Decimal | None = None,
    use_default_stop: bool = True,
    source: str = "staged_tv_presets",
    stage: str | None = "EARLY_STAGE_IGNITION",
    early_ignition_detected: bool | None = True,
    peak_confirmed: bool | None = False,
    daily_change_pct: Decimal | None = Decimal("4.5"),
    liquidity_tier: str | None = "LARGE_CAP_LIQUID",
    price_tier: str | None = None,
    is_flagship_liquid: bool = False,
    dollar_vol: Decimal | None = Decimal("150000000"),
    alert_type: str | None = None,
    opportunity_track: str | None = None,
    early_momentum_rocket: bool = False,
    list_memberships: tuple[str, ...] = (),
    confirm_delay_sec: int | None = 30,
) -> AlertEventRecord:
    resolved_stop = stop_price
    if resolved_stop is None and use_default_stop and entry_price is not None and side is not None:
        norm_side = side.strip().upper()
        mult = Decimal("0.985") if norm_side in {"BUY", "LONG"} else Decimal("1.015")
        resolved_stop = (entry_price * mult).quantize(Decimal("0.01"))
    return AlertEventRecord(
        alert_id=alert_id,
        symbol=symbol,
        side=side,
        alert_ts_utc=alert_ts_utc,
        entry_price=entry_price,
        stop_price=resolved_stop,
        source=source,
        stage=stage,
        early_ignition_detected=early_ignition_detected,
        peak_confirmed=peak_confirmed,
        daily_change_pct=daily_change_pct,
        liquidity_tier=liquidity_tier,
        price_tier=price_tier,
        is_flagship_liquid=is_flagship_liquid,
        dollar_vol=dollar_vol,
        alert_type=alert_type,
        opportunity_track=opportunity_track,
        early_momentum_rocket=early_momentum_rocket,
        list_memberships=list_memberships,
        confirm_delay_sec=confirm_delay_sec,
    )


def _snap(
    *,
    symbol: str,
    eval_ts_utc: datetime,
    price: Decimal,
    open: Decimal | None = None,
    high: Decimal | None = None,
    low: Decimal | None = None,
    bar_open_ts_utc: datetime | None = None,
    bar_interval_sec: int | None = None,
    source: str = "forward_bar",
    auto_bar_open: bool = True,
) -> ForwardPriceSnapshot:
    resolved_open_ts = bar_open_ts_utc
    has_ohlc = open is not None or high is not None or low is not None
    if resolved_open_ts is None and bar_interval_sec is None and has_ohlc and auto_bar_open:
        resolved_open_ts = eval_ts_utc - timedelta(seconds=60)
    return ForwardPriceSnapshot(
        symbol=symbol,
        eval_ts_utc=eval_ts_utc,
        price=price,
        open=open,
        high=high,
        low=low,
        bar_open_ts_utc=resolved_open_ts,
        bar_interval_sec=bar_interval_sec,
        source=source,
    )


def test_causal_lookahead_rejected_fail_closed() -> None:
    """Snapshots with eval_ts_utc <= alert_ts_utc are strictly rejected fail-closed."""
    alert_past = _alert(alert_id="a-past", symbol="NVDA", alert_ts_utc=BASE_TS)
    alert_equal = _alert(alert_id="a-equal", symbol="MSFT", alert_ts_utc=BASE_TS)
    snapshots = [
        _snap(
            symbol="NVDA",
            eval_ts_utc=BASE_TS - timedelta(seconds=1),
            price=Decimal("115.00"),
            high=Decimal("120.00"),
            low=Decimal("100.00"),
        ),
        _snap(
            symbol="MSFT",
            eval_ts_utc=BASE_TS,
            price=Decimal("110.00"),
            high=Decimal("112.00"),
            low=Decimal("99.50"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[alert_past, alert_equal],
        forward_snapshots=snapshots,
        generated_at_utc=FIXED_GENERATED_AT,
    )

    assert manifest["total_alerts_ingested"] == 2
    assert manifest["usable_denominator"] == 0
    assert manifest["missing_horizon_count"] == 0
    assert manifest["causal_rejected_count"] == 2
    assert manifest["causal_rejected_alerts_count"] == 2
    assert manifest["causal_rejected_bar_observations_count"] == 2
    assert manifest["denominator_audit"]["identity_holds"] is True
    assert manifest["ingestion_audit"]["ingestion_identity_holds"] is True
    for rec in manifest["records"]:
        assert rec["causal_rejected"] is True
        assert rec["classification"] == "PENDING_OUTCOME"
        assert rec["mfe_bps"] is None
        assert rec["mae_bps"] is None
        assert rec["net_bps"] is None
        assert rec["r_multiple"] is None
        assert rec["highest_lossless_tier_reached"] == "NONE"

    # W49C: Dual UTC + America/New_York sealed-holdout firewall (2026-10-02..2026-10-15)
    assert manifest["holdout_rows_opened"] == HOLDOUT_ROWS_OPENED == 0
    assert manifest["sealed_holdout_window"] == "2026-10-02..2026-10-15"

    for bad_ts in (
        datetime(2026, 10, 2, 14, 30, 0, tzinfo=UTC),  # interior holdout start
        datetime(2026, 10, 15, 19, 0, 0, tzinfo=UTC),  # interior holdout end
        datetime(2026, 10, 2, 1, 30, 0, tzinfo=UTC),  # UTC=2026-10-02 (holdout), ET=2026-10-01
        datetime(2026, 10, 16, 1, 30, 0, tzinfo=UTC),  # UTC=2026-10-16, ET=2026-10-15 (holdout)
    ):
        # FIT_PREWALL always raises HoldoutLeakageError; LIVE_RECORD_SHADOW raises when strict.
        for mode, strict_flag in (("FIT_PREWALL", False), ("LIVE_RECORD_SHADOW", True)):
            with pytest.raises(HoldoutLeakageError):
                build_post_alert_performance_manifest(
                    alerts=[_alert(alert_id="ho-a", symbol="NVDA", alert_ts_utc=bad_ts)],
                    forward_snapshots=[],
                    grading_mode=mode,
                    strict_holdout_raise=strict_flag,
                    generated_at_utc=FIXED_GENERATED_AT,
                )
        with pytest.raises(HoldoutLeakageError):
            build_post_alert_performance_manifest(
                alerts=[
                    _alert(
                        alert_id="ho-pre",
                        symbol="NVDA",
                        alert_ts_utc=datetime(2026, 10, 1, 14, 30, 0, tzinfo=UTC),
                    )
                ],
                forward_snapshots=[
                    _snap(symbol="NVDA", eval_ts_utc=bad_ts, price=Decimal("101.00"))
                ],
                grading_mode="LIVE_RECORD_SHADOW",
                strict_holdout_raise=True,
                generated_at_utc=FIXED_GENERATED_AT,
            )

        # Default LIVE_RECORD_SHADOW (strict_holdout_raise=False, #492 Sentinel contract):
        # quarantines dual UTC+ET holdout rows ungraded (holdout_rows_opened=0, optuna_ready=False).
        q_manifest = build_post_alert_performance_manifest(
            alerts=[_alert(alert_id="ho-q", symbol="NVDA", alert_ts_utc=bad_ts)],
            forward_snapshots=[
                _snap(
                    symbol="NVDA",
                    eval_ts_utc=bad_ts + timedelta(minutes=5),
                    price=Decimal("104.00"),
                )
            ],
            grading_mode="LIVE_RECORD_SHADOW",
            generated_at_utc=FIXED_GENERATED_AT,
        )
        assert q_manifest["usable_denominator"] == 0
        assert q_manifest["causal_rejected_alerts_count"] == 1
        assert q_manifest["holdout_rows_opened"] == 0
        assert q_manifest["records"][0]["pending_reason"] == "SEALED_HOLDOUT_WINDOW_REJECTED"
        q_sig = q_manifest["compounding_tuning_signals"]
        assert q_sig["optuna_ready"] is False
        assert q_sig["holdout_contaminated"] is True
        assert "SEALED_HOLDOUT_CONTAMINATION" in q_sig["optuna_refusal_reasons"]

    # Holdout snapshot bar_open_ts_utc fails closed (strict raises; default quarantines & blocks)
    ho_open_snap = _snap(
        symbol="NVDA",
        eval_ts_utc=datetime(2026, 10, 16, 14, 35, 0, tzinfo=UTC),
        bar_open_ts_utc=datetime(2026, 10, 15, 19, 59, 0, tzinfo=UTC),
        price=Decimal("101.00"),
        high=Decimal("102.00"),
        low=Decimal("100.00"),
    )
    with pytest.raises(HoldoutLeakageError):
        build_post_alert_performance_manifest(
            alerts=[_alert(alert_id="ho-open", symbol="NVDA", alert_ts_utc=BASE_TS)],
            forward_snapshots=[ho_open_snap],
            grading_mode="LIVE_RECORD_SHADOW",
            strict_holdout_raise=True,
            generated_at_utc=FIXED_GENERATED_AT,
        )
    q_open = build_post_alert_performance_manifest(
        alerts=[_alert(alert_id="ho-open-q", symbol="NVDA", alert_ts_utc=BASE_TS)],
        forward_snapshots=[ho_open_snap],
        grading_mode="LIVE_RECORD_SHADOW",
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert q_open["usable_denominator"] == 0
    assert q_open["holdout_rows_opened"] == 0
    assert q_open["compounding_tuning_signals"]["holdout_contaminated"] is True
    assert q_open["compounding_tuning_signals"]["optuna_ready"] is False

    # Non-bool strict_holdout_raise rejected fail-closed
    for bad_strict in (1, "true", None):
        with pytest.raises(ValueError, match="strict_holdout_raise"):
            build_post_alert_performance_manifest(
                alerts=[],
                forward_snapshots=[],
                strict_holdout_raise=cast(Any, bad_strict),
                generated_at_utc=FIXED_GENERATED_AT,
            )

    # FIT_PREWALL blocks post-holdout (> 2026-10-01) while allowing <= 2026-10-01
    with pytest.raises(HoldoutLeakageError):
        build_post_alert_performance_manifest(
            alerts=[
                _alert(
                    alert_id="fit-post",
                    symbol="NVDA",
                    alert_ts_utc=datetime(2026, 10, 16, 14, 30, 0, tzinfo=UTC),
                )
            ],
            forward_snapshots=[],
            grading_mode="FIT_PREWALL",
            generated_at_utc=FIXED_GENERATED_AT,
        )
    fit_ok = build_post_alert_performance_manifest(
        alerts=[
            _alert(
                alert_id="fit-ok",
                symbol="NVDA",
                alert_ts_utc=datetime(2026, 10, 1, 14, 30, 0, tzinfo=UTC),
            )
        ],
        forward_snapshots=[
            _snap(
                symbol="NVDA",
                eval_ts_utc=datetime(2026, 10, 1, 14, 35, 0, tzinfo=UTC),
                price=Decimal("102.00"),
            )
        ],
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    assert fit_ok["grading_mode"] == "FIT_PREWALL"
    assert fit_ok["holdout_rows_opened"] == 0
    assert fit_ok["usable_denominator"] == 1


def test_mixed_lookahead_and_causal_bars_drops_only_lookahead_and_preserves_alert_identity() -> (
    None
):
    """P1-1: Lookahead bar drops without breaking alert-scoped denominator identity."""
    alert_mixed = _alert(
        alert_id="a-mixed",
        symbol="MU",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("98.50"),
        alert_ts_utc=BASE_TS,
    )
    # Missing-entry alert that ALSO has an early bar must NOT be double-counted across buckets.
    alert_no_entry = _alert(
        alert_id="a-noentry-with-early",
        symbol="AAPL",
        entry_price=None,
        stop_price=None,
        alert_ts_utc=BASE_TS,
    )
    snapshots = [
        _snap(
            symbol="MU",
            eval_ts_utc=BASE_TS - timedelta(seconds=5),
            price=Decimal("125.00"),
            high=Decimal("130.00"),
            low=Decimal("100.00"),
        ),
        _snap(
            symbol="MU",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            price=Decimal("100.50"),
            high=Decimal("100.50"),
            low=Decimal("99.90"),
        ),
        _snap(
            symbol="AAPL",
            eval_ts_utc=BASE_TS - timedelta(seconds=10),
            price=Decimal("220.00"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[alert_mixed, alert_no_entry],
        forward_snapshots=snapshots,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )

    assert manifest["total_alerts_ingested"] == 2
    assert manifest["usable_denominator"] == 1
    assert manifest["missing_horizon_count"] == 1
    assert manifest["causal_rejected_count"] == 0
    assert manifest["causal_rejected_alerts_count"] == 0
    assert manifest["causal_rejected_bar_observations_count"] == 2
    assert (
        manifest["usable_denominator"]
        + manifest["missing_horizon_count"]
        + manifest["causal_rejected_alerts_count"]
        == manifest["total_alerts_ingested"]
    )
    assert manifest["denominator_audit"]["identity_holds"] is True
    assert manifest["denominator_audit"]["causal_rejected_snapshot_observations_count"] == 2

    by_id = {r["alert_id"]: r for r in manifest["records"]}
    rec = by_id["a-mixed"]
    assert Decimal(rec["mfe_bps"]) == Decimal("50.0000")
    assert Decimal(rec["mae_bps"]) == Decimal("-10.0000")
    assert Decimal(rec["net_bps"]) == Decimal("42.0000")
    assert rec["highest_lossless_tier_reached"] == "T1_BE_10BP"
    assert rec["causal_rejected_bars_count"] == 1
    assert by_id["a-noentry-with-early"]["pending_reason"] == "MISSING_ENTRY_PRICE_AT_ALERT_TS"
    assert by_id["a-noentry-with-early"]["causal_rejected"] is False


def test_usable_denominator_strictly_separate_from_missing_horizon() -> None:
    """Missing forward quotes & missing entry prices stay PENDING_OUTCOME, never coerced to 0."""
    graded = _alert(alert_id="a-ok", symbol="SOXL", entry_price=Decimal("100.00"))
    no_fwd = _alert(alert_id="a-nofwd", symbol="MSTZ", entry_price=Decimal("15.00"))
    no_entry = _alert(
        alert_id="a-noentry",
        symbol="NXL",
        entry_price=None,
        stop_price=None,
        source="tv_cloud_alerts_live_cache",
    )

    snapshots = [
        _snap(
            symbol="SOXL",
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            price=Decimal("102.50"),
            high=Decimal("102.50"),
            low=Decimal("99.80"),
        ),
        _snap(
            symbol="NXL",
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            price=Decimal("1.55"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[graded, no_fwd, no_entry],
        forward_snapshots=snapshots,
        generated_at_utc=FIXED_GENERATED_AT,
    )

    assert manifest["total_alerts_ingested"] == 3
    assert manifest["usable_denominator"] == 1
    assert manifest["missing_horizon_count"] == 2
    assert manifest["causal_rejected_count"] == 0
    assert manifest["denominator_audit"]["identity_holds"] is True
    by_id = {r["alert_id"]: r for r in manifest["records"]}

    assert by_id["a-ok"]["classification"] == "TRUE_EARLY_META_TREND"
    for pending_id in ("a-nofwd", "a-noentry"):
        rec = by_id[pending_id]
        assert rec["classification"] == "PENDING_OUTCOME"
        assert rec["mfe_bps"] is None
        assert rec["mae_bps"] is None
        assert rec["gross_bps"] is None
        assert rec["net_bps"] is None
        assert rec["r_multiple"] is None
        assert rec["highest_lossless_tier_reached"] == "NONE"

    empty_manifest = build_post_alert_performance_manifest(
        alerts=[no_fwd],
        forward_snapshots=[],
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert empty_manifest["usable_denominator"] == 0
    assert empty_manifest["missing_horizon_count"] == 1
    assert empty_manifest["denominator_audit"]["identity_holds"] is True
    sig = empty_manifest["compounding_tuning_signals"]
    assert sig["optuna_ready"] is False
    assert sig["early_vs_chase_ratio"] is None
    assert sig["false_alarm_rate"] is None
    assert sig["mean_net_bps"] is None
    assert sig["recommended_confirm_window_adjustment"]["direction"] == "HOLD_INSUFFICIENT_DATA"


def test_classification_taxonomy_early_extended_winner_chase_noise_and_pending() -> None:
    """Classifies TRUE_EARLY_META_TREND, EXTENDED_ENTRY_WINNER, CHASE_TRAP, NOISE, PENDING."""
    alerts = [
        _alert(
            alert_id="early-long",
            symbol="XENE",
            side="LONG",
            entry_price=Decimal("50.00"),
            stop_price=Decimal("49.00"),
            stage="EARLY_STAGE_IGNITION",
            daily_change_pct=Decimal("3.2"),
        ),
        _alert(
            alert_id="early-short",
            symbol="ORCZ",
            side="SHORT",
            entry_price=Decimal("20.00"),
            stop_price=Decimal("20.40"),
            stage="EARLY_STAGE_IGNITION",
            daily_change_pct=Decimal("-4.0"),
        ),
        _alert(
            alert_id="extended-winner",
            symbol="BABA",
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("99.00"),
            stage="PARABOLIC_CLIMAX_SURGE",
            peak_confirmed=True,
            daily_change_pct=Decimal("45.0"),
        ),
        _alert(
            alert_id="chase-parabolic",
            symbol="LIDR",
            side="LONG",
            entry_price=Decimal("2.00"),
            stop_price=Decimal("1.96"),
            stage="PARABOLIC_CLIMAX_SURGE",
            peak_confirmed=True,
            daily_change_pct=Decimal("85.0"),
            price_tier="SMALLCAP_EARLY_1_TO_10",
            liquidity_tier="SMALLCAP_EARLY_1_TO_10",
            dollar_vol=Decimal("8000000"),
        ),
        _alert(
            alert_id="chase-immediate-fade",
            symbol="AMD",
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("98.50"),
            stage="EARLY_STAGE_IGNITION",
            daily_change_pct=Decimal("4.5"),
        ),
        _alert(
            alert_id="noise-whipsaw",
            symbol="AG",
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("99.50"),
            stage="EARLY_STAGE_IGNITION",
            daily_change_pct=Decimal("2.0"),
        ),
        _alert(
            alert_id="noise-stall",
            symbol="ORCL",
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("98.50"),
            stage="EARLY_STAGE_IGNITION",
            daily_change_pct=Decimal("1.8"),
        ),
        _alert(
            alert_id="pending-none",
            symbol="SNXX",
            side="LONG",
            entry_price=Decimal("15.78"),
            stop_price=Decimal("15.55"),
        ),
    ]

    snapshots = [
        _snap(
            symbol="XENE",
            eval_ts_utc=BASE_TS + timedelta(minutes=10),
            price=Decimal("52.00"),
            high=Decimal("52.20"),
            low=Decimal("49.80"),
        ),
        _snap(
            symbol="ORCZ",
            eval_ts_utc=BASE_TS + timedelta(minutes=10),
            price=Decimal("19.40"),
            high=Decimal("20.04"),
            low=Decimal("19.35"),
        ),
        _snap(
            symbol="BABA",
            eval_ts_utc=BASE_TS + timedelta(minutes=10),
            price=Decimal("103.00"),
            high=Decimal("103.10"),
            low=Decimal("99.80"),
        ),
        _snap(
            symbol="LIDR",
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            price=Decimal("1.92"),
            high=Decimal("2.01"),
            low=Decimal("1.90"),
        ),
        _snap(
            symbol="AMD",
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            price=Decimal("97.50"),
            high=Decimal("99.90"),
            low=Decimal("97.50"),
        ),
        _snap(
            symbol="AG",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("100.06"),
            high=Decimal("100.08"),
            low=Decimal("99.95"),
        ),
        _snap(
            symbol="AG",
            eval_ts_utc=BASE_TS + timedelta(minutes=3),
            price=Decimal("99.45"),
            high=Decimal("100.00"),
            low=Decimal("99.45"),
        ),
        _snap(
            symbol="ORCL",
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            price=Decimal("100.10"),
            high=Decimal("100.45"),
            low=Decimal("99.80"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=alerts,
        forward_snapshots=snapshots,
        generated_at_utc=FIXED_GENERATED_AT,
    )

    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert by_id["early-long"]["classification"] == "TRUE_EARLY_META_TREND"
    assert by_id["early-short"]["classification"] == "TRUE_EARLY_META_TREND"
    assert by_id["extended-winner"]["classification"] == "EXTENDED_ENTRY_WINNER"
    assert by_id["extended-winner"]["extended_chase_entry"] is True
    assert by_id["chase-parabolic"]["classification"] == "POST_INCENTIVE_CHASE_TRAP"
    assert by_id["chase-immediate-fade"]["classification"] == "POST_INCENTIVE_CHASE_TRAP"
    assert by_id["noise-whipsaw"]["classification"] == "FALSE_ALARM_NOISE"
    assert by_id["noise-stall"]["classification"] == "FALSE_ALARM_NOISE"
    assert by_id["pending-none"]["classification"] == "PENDING_OUTCOME"

    assert manifest["usable_denominator"] == 7
    assert manifest["missing_horizon_count"] == 1
    assert manifest["denominator_audit"]["identity_holds"] is True
    assert manifest["classification_counts"] == {
        "TRUE_EARLY_META_TREND": 2,
        "EXTENDED_ENTRY_WINNER": 1,
        "POST_INCENTIVE_CHASE_TRAP": 2,
        "FALSE_ALARM_NOISE": 2,
        "PENDING_OUTCOME": 1,
    }


def test_four_tier_lossless_ladder_progression_and_stop_lockout() -> None:
    """Verifies NONE -> T1 -> T2 -> T3 -> T4 and strict stop-aware realized math (P1-2)."""
    alerts = [
        _alert(alert_id="t0", symbol="S0", entry_price=Decimal("100"), stop_price=Decimal("99")),
        _alert(alert_id="t1", symbol="S1", entry_price=Decimal("100"), stop_price=Decimal("99")),
        _alert(alert_id="t2", symbol="S2", entry_price=Decimal("100"), stop_price=Decimal("99")),
        _alert(alert_id="t3", symbol="S3", entry_price=Decimal("100"), stop_price=Decimal("99")),
        _alert(alert_id="t4", symbol="S4", entry_price=Decimal("100"), stop_price=Decimal("99")),
        _alert(
            alert_id="t4-short",
            symbol="S5",
            side="SHORT",
            entry_price=Decimal("100"),
            stop_price=Decimal("101"),
        ),
        _alert(
            alert_id="stopped-first",
            symbol="S6",
            entry_price=Decimal("100"),
            stop_price=Decimal("99"),
        ),
    ]

    snapshots = [
        _snap(symbol="S0", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.05")),
        _snap(symbol="S1", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.25")),
        _snap(symbol="S2", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("101.10")),
        _snap(symbol="S3", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("102.20")),
        _snap(symbol="S4", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("103.15")),
        _snap(
            symbol="S5",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("96.80"),
            high=Decimal("100.10"),
            low=Decimal("96.80"),
        ),
        _snap(
            symbol="S6",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("98.95"),
            high=Decimal("100.02"),
            low=Decimal("98.90"),
        ),
        _snap(
            symbol="S6",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            price=Decimal("104.00"),
            high=Decimal("104.00"),
            low=Decimal("99.50"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=alerts,
        forward_snapshots=snapshots,
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )

    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert by_id["t0"]["highest_lossless_tier_reached"] == "NONE"
    assert by_id["t1"]["highest_lossless_tier_reached"] == "T1_BE_10BP"
    assert by_id["t2"]["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"
    assert by_id["t3"]["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert by_id["t4"]["highest_lossless_tier_reached"] == "T4_3R_CLIMAX_REV"
    assert by_id["t4-short"]["highest_lossless_tier_reached"] == "T4_3R_CLIMAX_REV"
    assert Decimal(by_id["t4-short"]["r_multiple"]) == Decimal("3.2000")

    stopped = by_id["stopped-first"]
    assert stopped["highest_lossless_tier_reached"] == "NONE"
    assert stopped["stopped_out"] is True
    assert stopped["stopped_out_before_be10bp"] is True
    # P1-2: realized gross/net/R and pre-stop MFE/MAE honor stop-out, NEVER post-stop +4R bounce!
    assert Decimal(stopped["gross_bps"]) == Decimal("-100.0000")
    assert Decimal(stopped["net_bps"]) == Decimal("-100.0000")
    assert Decimal(stopped["r_multiple"]) == Decimal("-1.0000")
    assert Decimal(stopped["lossless_ladder_exit_bps"]) == Decimal("-100.0000")
    assert Decimal(stopped["mfe_bps"]) == Decimal("0.0000")
    assert Decimal(stopped["mfe_r"]) == Decimal("0.0000")
    assert Decimal(stopped["mae_bps"]) == Decimal("-100.0000")
    assert Decimal(stopped["mae_r"]) == Decimal("-1.0000")
    # Full-horizon counterfactual telemetry is published under explicit separate keys.
    assert Decimal(stopped["mark_to_horizon_net_bps"]) == Decimal("400.0000")
    assert Decimal(stopped["full_horizon_mfe_bps"]) == Decimal("400.0000")


def test_track1_vs_track2_segmentation_and_optuna_tuning_signals() -> None:
    """Segments Track 1 vs Track 2 cleanly and emits Optuna-ready per-track tuning signals."""
    alerts = [
        _alert(
            alert_id="trk1-nvda",
            symbol="NVDA",
            entry_price=Decimal("120.00"),
            stop_price=Decimal("118.20"),
            liquidity_tier="FLAGSHIP_LIQUID",
            is_flagship_liquid=True,
            dollar_vol=Decimal("5000000000"),
            list_memberships=("lossless_high_liq_mid_large_caps",),
        ),
        _alert(
            alert_id="trk1-amd-1",
            symbol="AMD",
            entry_price=Decimal("444.00"),
            stop_price=Decimal("439.00"),
            liquidity_tier="FLAGSHIP_LIQUID",
            is_flagship_liquid=True,
            dollar_vol=Decimal("2000000000"),
        ),
        _alert(
            alert_id="trk2-ggr",
            symbol="GGR",
            entry_price=Decimal("1.40"),
            stop_price=Decimal("1.35"),
            price_tier="SMALLCAP_EARLY_1_TO_10",
            liquidity_tier="SMALLCAP_EARLY_1_TO_10",
            is_flagship_liquid=False,
            dollar_vol=Decimal("12000000"),
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            early_momentum_rocket=True,
        ),
        _alert(
            alert_id="trk2-lidr",
            symbol="LIDR",
            entry_price=Decimal("1.20"),
            stop_price=Decimal("1.17"),
            stage="PARABOLIC_CLIMAX_SURGE",
            peak_confirmed=True,
            daily_change_pct=Decimal("90.0"),
            price_tier="SMALLCAP_EARLY_1_TO_10",
            liquidity_tier="SMALLCAP_EARLY_1_TO_10",
            is_flagship_liquid=False,
            dollar_vol=Decimal("9000000"),
        ),
    ]

    snapshots = [
        _snap(
            symbol="NVDA",
            eval_ts_utc=BASE_TS + timedelta(minutes=15),
            price=Decimal("123.60"),
            high=Decimal("123.80"),
            low=Decimal("119.80"),
        ),
        _snap(
            symbol="AMD",
            eval_ts_utc=BASE_TS + timedelta(minutes=15),
            price=Decimal("432.00"),
            high=Decimal("443.50"),
            low=Decimal("432.00"),
        ),
        _snap(
            symbol="GGR",
            eval_ts_utc=BASE_TS + timedelta(minutes=15),
            price=Decimal("1.52"),
            high=Decimal("1.55"),
            low=Decimal("1.39"),
        ),
        _snap(
            symbol="LIDR",
            eval_ts_utc=BASE_TS + timedelta(minutes=15),
            price=Decimal("1.10"),
            high=Decimal("1.20"),
            low=Decimal("1.10"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=alerts,
        forward_snapshots=snapshots,
        generated_at_utc=FIXED_GENERATED_AT,
    )

    assert manifest["denominator_audit"]["identity_holds"] is True
    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert by_id["trk1-nvda"]["track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert by_id["trk1-amd-1"]["track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert by_id["trk2-ggr"]["track"] == TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert by_id["trk2-lidr"]["track"] == TRACK_2_SMALL_CAP_EARLY_EXTREME

    tracks = manifest["by_track"]
    assert tracks[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["usable_denominator"] == 2
    assert tracks[TRACK_2_SMALL_CAP_EARLY_EXTREME]["usable_denominator"] == 2

    sig = manifest["compounding_tuning_signals"]
    # W49C: DEFAULT_MIN_OPTUNA_USABLE_ALERTS raised 3 -> 30; 4 alerts fail closed!
    assert DEFAULT_MIN_OPTUNA_USABLE_ALERTS == 30
    assert sig["optuna_ready"] is False
    assert sig["any_track_optuna_ready"] is False
    assert sig["min_optuna_sample_size"] == 30
    assert "INSUFFICIENT_MATURE_ALERTS" in sig["optuna_refusal_reasons"]
    assert "INSUFFICIENT_NYSE_SESSIONS" in sig["optuna_refusal_reasons"]
    assert "MISSING_OR_INVALID_CPCV_PBO" in sig["optuna_refusal_reasons"]
    assert Decimal(sig["early_vs_chase_ratio"]) == Decimal("1.0000")
    assert Decimal(sig["false_alarm_rate"]) == Decimal("0.0000")
    assert Decimal(sig["chase_trap_rate"]) == Decimal("0.5000")
    assert "AMD" in sig["toxic_symbol_quarantine_symbols"]
    assert "LIDR" in sig["toxic_symbol_quarantine_symbols"]
    assert "NVDA" not in sig["toxic_symbol_quarantine_symbols"]
    assert sig["recommended_confirm_window_adjustment"]["direction"] == "HOLD_INSUFFICIENT_SAMPLE"
    assert sig["recommended_confirm_window_adjustment"]["delta_sec"] == 0

    # W49C: Full canonical #468 gate verification (>=30 alerts, >=20 NYSE sessions, >=60% cov,
    # positive net & monotonic objective, AND 0.0 <= cpcv_pbo < 0.50).
    def _build_fit_cohort(
        n_mature: int = 30,
        *,
        n_sessions: int = 20,
        n_pending: int = 0,
        n_chase: int = 12,
        win_px: Decimal = Decimal("104.00"),
        chase_px: Decimal = Decimal("98.50"),
    ) -> tuple[list[AlertEventRecord], list[ForwardPriceSnapshot]]:
        c_alerts: list[AlertEventRecord] = []
        c_snaps: list[ForwardPriceSnapshot] = []
        for idx in range(n_mature):
            ts = _fit_session_ts(idx, session_count=n_sessions)
            sym = f"T1S{idx:02d}"
            is_chase = idx < n_chase
            c_alerts.append(
                _alert(
                    alert_id=f"fit-{idx}",
                    symbol=sym,
                    alert_ts_utc=ts,
                    entry_price=Decimal("100.00"),
                    stop_price=Decimal("98.50"),
                    dollar_vol=Decimal("50000000"),
                    peak_confirmed=is_chase,
                )
            )
            c_snaps.append(
                _snap(
                    symbol=sym,
                    eval_ts_utc=ts + timedelta(minutes=15),
                    price=chase_px if is_chase else win_px,
                    high=Decimal("100.00") if is_chase else win_px,
                    low=chase_px if is_chase else Decimal("99.80"),
                )
            )
        for pidx in range(n_pending):
            ts = _fit_session_ts(pidx, session_count=n_sessions)
            c_alerts.append(
                _alert(
                    alert_id=f"pend-{pidx}",
                    symbol=f"PND{pidx:02d}",
                    alert_ts_utc=ts,
                    entry_price=Decimal("100.00"),
                    stop_price=Decimal("98.50"),
                    dollar_vol=Decimal("50000000"),
                )
            )
        return c_alerts, c_snaps

    # 1) All 6 canonical #468 gates pass -> optuna_ready=True & TIGHTEN_ANTI_CHASE
    ok_alerts, ok_snaps = _build_fit_cohort(n_mature=30, n_sessions=20, n_chase=12)
    m_ok = build_post_alert_performance_manifest(
        alerts=ok_alerts,
        forward_snapshots=ok_snaps,
        cpcv_pbo_by_track={TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 0.25},
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    sig_ok = m_ok["compounding_tuning_signals"]
    assert sig_ok["optuna_ready"] is True
    assert sig_ok["any_track_optuna_ready"] is True
    assert sig_ok["optuna_refusal_reasons"] == []
    assert sig_ok["nyse_sessions_observed"] == 20
    assert sig_ok["coverage_ratio"] == 1.0
    assert sig_ok["monotonic_optuna_objective_bps"] > 0.0
    assert sig_ok["cpcv_pbo"] == 0.25
    assert sig_ok["recommended_confirm_window_adjustment"]["direction"] == "TIGHTEN_ANTI_CHASE"
    assert sig_ok["recommended_confirm_window_adjustment"]["delta_sec"] < 0
    assert sig_ok["by_track_signals"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["optuna_ready"] is True
    assert sig_ok["by_track_signals"][TRACK_2_SMALL_CAP_EARLY_EXTREME]["optuna_ready"] is False

    # 2) Missing / bool / NaN / >=0.50 PBO -> fail-closed
    for bad_pbo, expected_reason in (
        (None, "MISSING_OR_INVALID_CPCV_PBO"),
        (True, "MISSING_OR_INVALID_CPCV_PBO"),
        (float("nan"), "MISSING_OR_INVALID_CPCV_PBO"),
        (-0.1, "MISSING_OR_INVALID_CPCV_PBO"),
        (0.50, "CPCV_PBO_ABOVE_THRESHOLD"),
        (0.75, "CPCV_PBO_ABOVE_THRESHOLD"),
    ):
        m_pbo = build_post_alert_performance_manifest(
            alerts=ok_alerts,
            forward_snapshots=ok_snaps,
            cpcv_pbo=cast(Any, bad_pbo),
            grading_mode="FIT_PREWALL",
            generated_at_utc=FIT_GENERATED_AT,
        )
        assert m_pbo["compounding_tuning_signals"]["optuna_ready"] is False
        assert expected_reason in m_pbo["compounding_tuning_signals"]["optuna_refusal_reasons"]

    # 3) 29 mature alerts (< 30) -> INSUFFICIENT_MATURE_ALERTS
    a29, s29 = _build_fit_cohort(n_mature=29, n_sessions=20, n_chase=0)
    m_29 = build_post_alert_performance_manifest(
        alerts=a29,
        forward_snapshots=s29,
        cpcv_pbo=0.20,
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    assert m_29["compounding_tuning_signals"]["optuna_ready"] is False
    assert (
        "INSUFFICIENT_MATURE_ALERTS" in m_29["compounding_tuning_signals"]["optuna_refusal_reasons"]
    )

    # 4) 19 NYSE sessions (< 20) -> INSUFFICIENT_NYSE_SESSIONS
    a19, s19 = _build_fit_cohort(n_mature=30, n_sessions=19, n_chase=0)
    m_19 = build_post_alert_performance_manifest(
        alerts=a19,
        forward_snapshots=s19,
        cpcv_pbo=0.20,
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    assert m_19["compounding_tuning_signals"]["optuna_ready"] is False
    assert (
        "INSUFFICIENT_NYSE_SESSIONS" in m_19["compounding_tuning_signals"]["optuna_refusal_reasons"]
    )

    # 5) Coverage < 0.60 (30 mature + 21 pending = 58.8%) -> LOW_MATURE_COVERAGE
    acov, scov = _build_fit_cohort(n_mature=30, n_sessions=20, n_pending=21, n_chase=0)
    m_cov = build_post_alert_performance_manifest(
        alerts=acov,
        forward_snapshots=scov,
        cpcv_pbo=0.20,
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    assert m_cov["compounding_tuning_signals"]["optuna_ready"] is False
    assert "LOW_MATURE_COVERAGE" in m_cov["compounding_tuning_signals"]["optuna_refusal_reasons"]

    # 6) Positive mean net (+3bp) but negative monotonic objective (-7bp) via chase-trap floor!
    amon, smon = _build_fit_cohort(
        n_mature=30,
        n_sessions=20,
        n_chase=12,
        win_px=Decimal("101.05"),
        chase_px=Decimal("98.50"),
    )
    m_mon = build_post_alert_performance_manifest(
        alerts=amon,
        forward_snapshots=smon,
        cost_bps_per_side=Decimal("0"),
        cpcv_pbo=0.20,
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    sig_mon = m_mon["compounding_tuning_signals"]
    assert Decimal(sig_mon["mean_net_bps"]) > Decimal("0")
    assert sig_mon["monotonic_optuna_objective_bps"] <= 0.0
    assert sig_mon["optuna_ready"] is False
    assert "NON_POSITIVE_OPTUNA_OBJECTIVE_BPS" in sig_mon["optuna_refusal_reasons"]

    # 7) Attempts to relax canonical #468 thresholds fail closed with ValueError under FIT_PREWALL
    for kw in (
        {"min_optuna_sample_size": 3},
        {"min_nyse_sessions": 10},
        {"min_coverage_ratio": 0.40},
        {"max_cpcv_pbo": 0.60},
    ):
        with pytest.raises(ValueError):
            build_post_alert_performance_manifest(
                alerts=ok_alerts,
                forward_snapshots=ok_snaps,
                grading_mode="FIT_PREWALL",
                generated_at_utc=FIT_GENERATED_AT,
                **cast(dict[str, Any], kw),
            )

    # 8) LIVE_RECORD_SHADOW clamps legacy min_optuna_sample_size<30 upward to 30 (never weaker!)
    #    and blocks optuna_ready even on a full 30-alert/20-session cohort if holdout-contaminated.
    m_clamped = build_post_alert_performance_manifest(
        alerts=ok_alerts[:4],
        forward_snapshots=ok_snaps[:4],
        cpcv_pbo=0.20,
        min_optuna_sample_size=2,
        grading_mode="LIVE_RECORD_SHADOW",
        generated_at_utc=FIT_GENERATED_AT,
    )
    assert m_clamped["compounding_tuning_signals"]["min_optuna_sample_size"] == 30
    assert m_clamped["compounding_tuning_signals"]["optuna_ready"] is False

    ho_poison_alert = _alert(
        alert_id="ho-poison-1",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 10, 6, 14, 30, 0, tzinfo=UTC),
    )
    m_poisoned = build_post_alert_performance_manifest(
        alerts=[*ok_alerts, ho_poison_alert],
        forward_snapshots=ok_snaps,
        cpcv_pbo=0.20,
        grading_mode="LIVE_RECORD_SHADOW",
        generated_at_utc=datetime(2026, 10, 20, 20, 0, tzinfo=UTC),
    )
    sig_poison = m_poisoned["compounding_tuning_signals"]
    assert m_poisoned["holdout_rows_opened"] == 0
    assert sig_poison["holdout_contaminated"] is True
    assert sig_poison["optuna_ready"] is False
    assert sig_poison["any_track_optuna_ready"] is False
    assert "SEALED_HOLDOUT_CONTAMINATION" in sig_poison["optuna_refusal_reasons"]
    assert (
        sig_poison["by_track_signals"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["optuna_ready"] is False
    )


def test_deterministic_sha256_seal_and_safety_invariants(tmp_path: Path) -> None:
    """Canonical SHA-256 seal detects top-level, nested, NaN, non-ASCII, and lock tampering."""
    alert = _alert(alert_id="seal-1", symbol="SOXX", entry_price=Decimal("200.00"))
    snap = _snap(
        symbol="SOXX",
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        price=Decimal("205.00"),
    )

    m1 = build_post_alert_performance_manifest(
        alerts=[alert],
        forward_snapshots=[snap],
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m2 = build_post_alert_performance_manifest(
        alerts=[alert],
        forward_snapshots=[snap],
        generated_at_utc=FIXED_GENERATED_AT,
    )

    assert m1["schema_version"] == SCHEMA_VERSION == "tier0.alert-after-performance.v1"
    assert m1["paper_only"] is PAPER_ONLY is True
    assert m1["live_execution_enabled"] is LIVE_EXECUTION_ENABLED is False
    assert m1["order_eligible"] is ORDER_ELIGIBLE is False
    assert m1["semi_auto_confirmed"] is SEMI_AUTO_CONFIRMED is False
    assert m1["mac_broker_ports"] == MAC_BROKER_PORTS == 0
    assert m1["risk_kernel_sha256"] == EXPECTED_RISK_KERNEL_SHA256
    assert m1["risk_kernel_immutable_verified"] is True

    assert len(m1["manifest_sha256"]) == 64
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert verify_manifest_sha256(m1) is True

    # Top-level tamper
    tampered = copy.deepcopy(m1)
    tampered["usable_denominator"] = 999
    assert verify_manifest_sha256(tampered) is False

    # Nested record tamper
    nested = copy.deepcopy(m1)
    nested["records"][0]["net_bps"] = "9999.0000"
    assert verify_manifest_sha256(nested) is False

    # Non-ASCII 64-character seal returns False cleanly (never raises TypeError)
    non_ascii = copy.deepcopy(m1)
    non_ascii["manifest_sha256"] = "\u00e9" * 64
    assert verify_manifest_sha256(non_ascii) is False

    # NaN in payload returns False cleanly (never raises ValueError)
    nan_manifest = copy.deepcopy(m1)
    nan_manifest["nan_probe"] = float("nan")
    assert verify_manifest_sha256(nan_manifest) is False

    # Even if resealed, tampering with safety locks or mac_broker_ports=False fails verification
    resealed_unsafe = copy.deepcopy(m1)
    resealed_unsafe["live_execution_enabled"] = True
    resealed_unsafe["manifest_sha256"] = compute_manifest_sha256(resealed_unsafe)
    assert verify_manifest_sha256(resealed_unsafe) is False

    resealed_bool_port = copy.deepcopy(m1)
    resealed_bool_port["mac_broker_ports"] = False
    resealed_bool_port["manifest_sha256"] = compute_manifest_sha256(resealed_bool_port)
    assert verify_manifest_sha256(resealed_bool_port) is False

    # W49C: Tampering holdout_rows_opened (1 or False) fails verification even if resealed
    for bad_ho in (1, False):
        resealed_ho = copy.deepcopy(m1)
        resealed_ho["holdout_rows_opened"] = bad_ho
        resealed_ho["manifest_sha256"] = compute_manifest_sha256(resealed_ho)
        assert verify_manifest_sha256(resealed_ho) is False

    # Metadata-only mover row inside sealed holdout fails closed in run_monitor_from_manifest_dir
    ho_dir = tmp_path / "holdout_mover_dir"
    ho_dir.mkdir()
    (ho_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-07T15:00:00+00:00",
                "entries": [
                    {
                        "symbol": "NVDA",
                        "dollar_vol": 200000000.0,
                        "bar_close_utc": "2026-10-07T14:35:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(HoldoutLeakageError):
        run_monitor_from_manifest_dir(
            manifest_dir=ho_dir,
            generated_at_utc=FIXED_GENERATED_AT,
        )

    # Immutable risk.py SHA-256 check must fail closed on tampering
    assert verify_risk_kernel_sha256() == EXPECTED_RISK_KERNEL_SHA256
    fake_risk = tmp_path / "risk.py"
    fake_risk.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RiskKernelImmutabilityError):
        verify_risk_kernel_sha256(fake_risk)


def test_cli_end_to_end_multi_manifest_fixture(tmp_path: Path) -> None:
    """End-to-end CLI ingestion across all 4 live manifest schemas with causal & stamp checks."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    staged_payload: dict[str, Any] = {
        "schema_version": "tier0.staged-tv-presets.v1",
        "updated_at_utc": "2026-12-16T14:30:05+00:00",
        "paper_only": True,
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "presets": [
            {
                "alert_id": "preset-xene",
                "symbol": "XENE",
                "side": "BUY",
                "trigger_price": 50.0,
                "stop_price": 49.25,
                "staged_at_utc": "2026-12-16T14:30:00+00:00",
                "session": "RTH",
                "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
            },
            {
                "alert_id": "preset-mstz",
                "symbol": "MSTZ",
                "side": "BUY",
                "trigger_price": 14.35,
                "stop_price": 14.14,
                "staged_at_utc": "2026-12-16T14:30:01+00:00",
                "session": "RTH",
            },
        ],
    }
    (pack_dir / "staged_tv_presets.json").write_text(json.dumps(staged_payload), encoding="utf-8")

    gr_payload: dict[str, Any] = {
        "schema_version": "tier0.tv-grand-rank-alerts.v1",
        "generated_at_utc": "2026-12-16T15:05:00+00:00",
        "alerts": [
            {
                "alert_type": "MEGA_TREND_MTF_UNANIMOUS",
                "symbol": "NVDA",
                "tv_symbol": "NASDAQ:NVDA",
                "side": "BUY",
                "early_momentum_rocket": False,
                "list_memberships": ["lossless_high_liq_mid_large_caps"],
                "lossless_trailing_stops": {"entry_px": 120.0, "initial_stop_px": 118.2},
                "payload": {
                    "alert_id": "gr-nvda-future",
                    "symbol": "NVDA",
                    "side": "BUY",
                    "trigger_price": 120.0,
                    "stop_price": 118.2,
                    "staged_at_utc": "2026-12-16T15:05:00+00:00",
                },
            },
            {
                "alert_type": "EARLY_EXTREME_VOL_BREAKPOINT",
                "symbol": "GGR",
                "tv_symbol": "NASDAQ:GGR",
                "side": "BUY",
                "early_momentum_rocket": True,
                "list_memberships": ["landscape_extreme_movers"],
                "lossless_trailing_stops": {"entry_px": 1.40, "initial_stop_px": 1.35},
                "payload": {
                    "alert_id": "gr-ggr-early",
                    "symbol": "GGR",
                    "side": "BUY",
                    "trigger_price": 1.40,
                    "stop_price": 1.35,
                    "staged_at_utc": "2026-12-16T14:35:00+00:00",
                },
            },
        ],
    }
    (pack_dir / "tv_grand_rank_alerts.json").write_text(json.dumps(gr_payload), encoding="utf-8")

    cloud_payload: dict[str, Any] = {
        "display_only": True,
        "order_eligible": False,
        "fetched_at_utc": "2026-12-16T14:55:00Z",
        "alerts": [
            {
                "active": True,
                "alert_id": 6251444736,
                "condition_type": "moving_up_percents",
                "last_fire_time": "2026-12-16T14:50:00Z",
                "resolution": "1",
                "symbol": "WATCHLIST:357504680",
            }
        ],
        "recent_alert_log_events": [
            {
                "tv_alert_id": 6251444736,
                "fire_id": 99001,
                "fired_at": "2026-12-16T14:50:00Z",
                "resolution": "1",
                "symbol": "NASDAQ:MB",
            }
        ],
    }
    (pack_dir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps(cloud_payload), encoding="utf-8"
    )

    movers_payload: dict[str, Any] = {
        "generated_at_utc": "2026-12-16T15:00:00+00:00",
        "entries": [
            {
                "symbol": "XENE",
                "last_price": 52.00,
                "daily_change_pct": 6.0,
                "liquidity_tier": "LARGE_CAP_LIQUID",
                "is_flagship_liquid": True,
                "dollar_vol": 180000000.0,
                "early_ignition_detected": True,
                "bar_close_utc": "2026-12-16T15:00:00+00:00",
            },
            {
                "symbol": "NVDA",
                "last_price": 122.00,
                "daily_change_pct": 3.0,
                "liquidity_tier": "FLAGSHIP_LIQUID",
                "is_flagship_liquid": True,
                "dollar_vol": 9000000000.0,
                "bar_close_utc": "2026-12-16T15:00:00+00:00",
            },
        ],
        "full_market_top_movers": [
            {
                "symbol": "GGR",
                "last_price": 1.56,
                "daily_change_pct": 16.0,
                "stage": "EARLY_STAGE_IGNITION",
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "liquidity_tier": "SMALLCAP_EARLY_1_TO_10",
                "dollar_vol": 15000000.0,
                "early_ignition_detected": True,
                "bar_close_utc": "2026-12-16T15:00:00+00:00",
            },
            # Intentionally unstamped row: MUST fail closed and NOT emit a forward snapshot
            {
                "symbol": "MB",
                "last_price": 4.88,
                "daily_change_pct": 59.48,
                "stage": "PARABOLIC_CLIMAX_SURGE",
                "price_tier": "SMALLCAP_EARLY_1_TO_10",
                "liquidity_tier": "SMALLCAP_EARLY_1_TO_10",
                "dollar_vol": 18000000.0,
            },
        ],
    }
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(movers_payload), encoding="utf-8"
    )

    out_path = tmp_path / "out" / "alert_after_performance_manifest.json"
    rc = main(
        [
            "--manifest-dir",
            str(manifest_dir),
            "--out",
            str(out_path),
            "--generated-at-utc",
            "2026-12-16T16:00:00+00:00",
        ]
    )
    assert rc == 0
    assert out_path.is_file()

    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert verify_manifest_sha256(persisted) is True
    assert persisted["schema_version"] == "tier0.alert-after-performance.v1"
    assert persisted["paper_only"] is True
    assert persisted["order_eligible"] is False
    assert persisted["live_execution_enabled"] is False
    assert persisted["semi_auto_confirmed"] is False
    assert persisted["mac_broker_ports"] == 0
    assert persisted["denominator_audit"]["identity_holds"] is True
    assert persisted["ingestion_audit"]["ingestion_identity_holds"] is True

    movers_prov = persisted["source_provenance"]["live_whole_market_movers_manifest"]
    assert movers_prov["unstamped_price_rows_rejected"] == 1
    assert len(movers_prov["sha256"]) == 64

    assert persisted["usable_denominator"] == 2
    assert persisted["missing_horizon_count"] == 2
    assert persisted["causal_rejected_count"] == 1
    assert persisted["causal_rejected_alerts_count"] == 1
    assert persisted["classification_counts"]["TRUE_EARLY_META_TREND"] == 2
    assert persisted["classification_counts"]["PENDING_OUTCOME"] == 3

    by_id = {r["alert_id"]: r for r in persisted["records"]}
    # W49C: XENE's mover entry is post-alert (OMITTED_POST_ALERT_LOOKAHEAD), so without causal
    # dollar_vol >= $15M it MUST fail closed to Track 2 (never fail-open into Track 1!).
    assert by_id["preset-xene"]["track"] == TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert persisted["holdout_rows_opened"] == 0
    assert persisted["sealed_holdout_window"] == "2026-10-02..2026-10-15"
    assert by_id["preset-xene"]["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert by_id["preset-xene"]["mover_context_status"] == "OMITTED_POST_ALERT_LOOKAHEAD"
    assert by_id["gr-ggr-early"]["track"] == TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert by_id["gr-ggr-early"]["highest_lossless_tier_reached"] == "T4_3R_CLIMAX_REV"
    assert by_id["gr-ggr-early"]["stage"] is None
    assert by_id["gr-nvda-future"]["causal_rejected"] is True
    assert by_id["preset-mstz"]["classification"] == "PENDING_OUTCOME"
    assert by_id["cloud_fire_99001"]["side"] == "LONG"
    assert by_id["cloud_fire_99001"]["pending_reason"] == "MISSING_ENTRY_PRICE_AT_ALERT_TS"

    out_cli = tmp_path / "cli_out.json"
    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{repo_src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_src
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tier0_sota.tv.post_alert_performance_monitor",
            "--manifest-dir",
            str(manifest_dir),
            "--out",
            str(out_cli),
            "--generated-at-utc",
            "2026-12-16T16:00:00+00:00",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    cli_manifest = json.loads(out_cli.read_text(encoding="utf-8"))
    assert cli_manifest["manifest_sha256"] == persisted["manifest_sha256"]

    direct = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert direct["manifest_sha256"] == persisted["manifest_sha256"]


def test_fail_closed_validation_naive_ts_nan_inf_inverted_stop_and_ohlc() -> None:
    """Rejects naive timestamps, NaN/Inf, inverted stops, bad OHLC, and unknown tracks."""
    naive = datetime(2026, 12, 16, 14, 30, 0)
    with pytest.raises(CausalGuardViolationError):
        AlertEventRecord(
            alert_id="naive-1",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=naive,
            entry_price=Decimal("100"),
        )

    with pytest.raises(CausalGuardViolationError):
        ForwardPriceSnapshot(symbol="NVDA", eval_ts_utc=naive, price=Decimal("101"))

    with pytest.raises(CausalGuardViolationError):
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=cast(Any, float("nan")),
            price=Decimal("101"),
        )

    with pytest.raises(CausalGuardViolationError):
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=BASE_TS,
            bar_open_ts_utc=BASE_TS + timedelta(seconds=1),
            price=Decimal("101"),
        )

    with pytest.raises(ValueError, match="finite"):
        AlertEventRecord(
            alert_id="nan-px",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=BASE_TS,
            entry_price=Decimal("NaN"),
        )

    with pytest.raises(ValueError, match="finite"):
        ForwardPriceSnapshot(symbol="NVDA", eval_ts_utc=BASE_TS, price=Decimal("Infinity"))

    with pytest.raises(ValueError, match="LONG stop_price"):
        AlertEventRecord(
            alert_id="bad-stop-long",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=BASE_TS,
            entry_price=Decimal("100"),
            stop_price=Decimal("101"),
        )

    with pytest.raises(ValueError, match="SHORT stop_price"):
        AlertEventRecord(
            alert_id="bad-stop-short",
            symbol="NVDA",
            side="SHORT",
            alert_ts_utc=BASE_TS,
            entry_price=Decimal("100"),
            stop_price=Decimal("99"),
        )

    with pytest.raises(ValueError, match="explicit_track"):
        AlertEventRecord(
            alert_id="bad-track",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=BASE_TS,
            entry_price=Decimal("100"),
            explicit_track=cast(Any, "UNKNOWN_TRACK"),
        )

    with pytest.raises(ValueError, match="high"):
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("100"),
            high=Decimal("99"),
            low=Decimal("98"),
        )

    with pytest.raises(ValueError, match="horizon bounds"):
        build_post_alert_performance_manifest(
            alerts=[],
            forward_snapshots=[],
            min_horizon_sec=300,
            max_horizon_sec=60,
            generated_at_utc=FIXED_GENERATED_AT,
        )

    with pytest.raises(CausalGuardViolationError, match="Inverted NBBO"):
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("100.00"),
            bid=Decimal("100.10"),
            ask=Decimal("100.05"),
        )


def test_ratchet_stop_locks_profit_after_t2_reversal_and_widen_noise_signal() -> None:
    """After T2_1R_LOCK_045R arms, bar-2 pullback locks +0.45R; Track 2 window stays untouched."""
    a1 = _alert(
        alert_id="ratchet-1",
        symbol="JBL",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    a2 = _alert(
        alert_id="noise-1",
        symbol="PFE",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    a3 = _alert(
        alert_id="noise-2",
        symbol="MRK",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    snaps = [
        _snap(
            symbol="JBL",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            bar_open_ts_utc=BASE_TS,
            price=Decimal("101.10"),
            high=Decimal("101.20"),
            low=Decimal("100.00"),
        ),
        _snap(
            symbol="JBL",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("99.80"),
            high=Decimal("101.00"),
            low=Decimal("99.80"),
        ),
        _snap(symbol="PFE", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("100.20")),
        _snap(symbol="MRK", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("99.85")),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[a1, a2, a3],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}
    jbl = by_id["ratchet-1"]
    assert jbl["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"
    assert jbl["stopped_out"] is True
    assert jbl["stopped_out_before_be10bp"] is False
    assert Decimal(jbl["gross_bps"]) == Decimal("45.0000")
    assert Decimal(jbl["net_bps"]) == Decimal("45.0000")
    assert Decimal(jbl["r_multiple"]) == Decimal("0.4500")
    assert Decimal(jbl["lossless_ladder_exit_bps"]) == Decimal("45.0000")
    assert Decimal(jbl["mae_bps"]) == Decimal("0.0000")
    assert Decimal(jbl["full_horizon_mae_bps"]) == Decimal("-20.0000")
    assert jbl["classification"] == "TRUE_EARLY_META_TREND"

    sig = manifest["compounding_tuning_signals"]
    # 3 usable alerts < canonical 30-alert floor -> must hold baseline 87/83
    assert sig["optuna_ready"] is False
    assert sig["recommended_confirm_window_adjustment"]["direction"] == "HOLD_INSUFFICIENT_SAMPLE"
    assert sig["recommended_confirm_window_adjustment"]["recommended_track1_confirm_sec"] == 87
    assert sig["recommended_confirm_window_adjustment"]["recommended_track2_confirm_sec"] == 83

    # Full 30-alert / 20-NYSE-session Track 1 high-noise positive-net cohort with valid PBO
    # triggers WIDEN_NOISE_FILTER (+10s -> 97s) while empty Track 2 keeps baseline 83s.
    widen_alerts: list[AlertEventRecord] = []
    widen_snaps: list[ForwardPriceSnapshot] = []
    for idx in range(30):
        ts = _fit_session_ts(idx, session_count=20)
        sym = f"WN{idx:02d}"
        is_winner = (
            idx < 12
        )  # 40% winners (+100bp), 60% noise (+15bp) -> high noise, low chase, net > 0
        widen_alerts.append(
            _alert(
                alert_id=f"widen-{idx}",
                symbol=sym,
                alert_ts_utc=ts,
                entry_price=Decimal("100.00"),
                stop_price=Decimal("99.00"),
                dollar_vol=Decimal("50000000"),
            )
        )
        widen_snaps.append(
            _snap(
                symbol=sym,
                eval_ts_utc=ts + timedelta(minutes=5),
                price=Decimal("101.50") if is_winner else Decimal("100.15"),
            )
        )
    m_widen = build_post_alert_performance_manifest(
        alerts=widen_alerts,
        forward_snapshots=widen_snaps,
        cost_bps_per_side=Decimal("0"),
        cpcv_pbo_by_track={TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 0.20},
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    sig_w = m_widen["compounding_tuning_signals"]
    assert sig_w["optuna_ready"] is True
    assert sig_w["recommended_confirm_window_adjustment"]["direction"] == "WIDEN_NOISE_FILTER"
    assert sig_w["recommended_confirm_window_adjustment"]["delta_sec"] > 0
    assert sig_w["recommended_confirm_window_adjustment"]["recommended_track1_confirm_sec"] == 97
    assert sig_w["recommended_confirm_window_adjustment"]["recommended_track2_confirm_sec"] == 83


def test_forward_snapshots_file_and_archived_parquet_dedup_vs_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-10: Exact duplicates deduplicate cleanly while colliding alert_ids are preserved."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    pl.DataFrame(
        [
            {
                "alert_id": "arch-mu",
                "symbol": "MU",
                "side": "BUY",
                "session": "PRE_MARKET",
                "trigger_price": 779.0,
                "stop_price": 769.27,
                "staged_at_utc": "2026-12-16T13:22:41+00:00",
                "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
                "rvol": 5.0,
                "peak_confirmed": False,
            },
            # Exact duplicate of live JSON preset -> MUST deduplicate to 1
            {
                "alert_id": "exact-dup",
                "symbol": "SOXL",
                "side": "BUY",
                "session": "RTH",
                "trigger_price": 34.0,
                "stop_price": 33.5,
                "staged_at_utc": "2026-12-16T14:30:00+00:00",
                "setup_archetype": "VCP_BREAKOUT",
                "rvol": 2.0,
                "peak_confirmed": False,
            },
            # Colliding alert_id with DIFFERENT timestamp & price -> MUST NOT be dropped!
            {
                "alert_id": "collide-soxl",
                "symbol": "SOXL",
                "side": "BUY",
                "session": "RTH",
                "trigger_price": 30.0,
                "stop_price": 29.5,
                "staged_at_utc": "2026-12-16T14:00:00+00:00",
                "setup_archetype": "VCP_BREAKOUT",
                "rvol": 2.0,
                "peak_confirmed": False,
            },
        ]
    ).write_parquet(pack_dir / "tv_staged_presets.parquet")

    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "exact-dup",
                        "symbol": "SOXL",
                        "side": "BUY",
                        "trigger_price": 34.0,
                        "stop_price": 33.5,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                    {
                        "alert_id": "collide-soxl",
                        "symbol": "SOXL",
                        "side": "BUY",
                        "trigger_price": 34.0,
                        "stop_price": 33.5,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    fwd_jsonl = tmp_path / "forward_bars.jsonl"
    fwd_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "symbol": "MU",
                        "bar_open_ts_utc": "2026-12-16T14:55:00+00:00",
                        "eval_ts_utc": "2026-12-16T15:00:00+00:00",
                        "price": 795.0,
                        "high": 796.0,
                        "low": 778.0,
                    }
                ),
                json.dumps(
                    {
                        "symbol": "SOXL",
                        "bar_open_ts_utc": "2026-12-16T14:55:00+00:00",
                        "eval_ts_utc": "2026-12-16T15:00:00+00:00",
                        "price": 35.2,
                        "high": 35.3,
                        "low": 33.9,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "manifest.json"
    rc = main(
        [
            "--manifest-dir",
            str(manifest_dir),
            "--forward-snapshots",
            str(fwd_jsonl),
            "--out",
            str(out_path),
            "--generated-at-utc",
            "2026-12-16T16:00:00+00:00",
        ]
    )
    assert rc == 0
    res = json.loads(out_path.read_text(encoding="utf-8"))
    ing = res["ingestion_audit"]
    assert ing["raw_source_rows_seen"] == 5
    assert ing["skipped_malformed_source_rows"] == 0
    assert ing["alerts_received_before_dedup"] == 5
    assert ing["exact_duplicates_deduplicated_count"] == 1
    assert ing["conflicting_alert_id_groups_count"] == 1
    assert ing["conflicting_alert_id_events_count"] == 1
    assert ing["ingestion_identity_holds"] is True
    assert res["total_alerts_ingested"] == 4
    assert res["usable_denominator"] == 4
    assert res["denominator_audit"]["identity_holds"] is True

    exact_recs = [r for r in res["records"] if r["alert_id"] == "exact-dup"]
    assert len(exact_recs) == 1
    assert exact_recs[0]["source"] == "staged_tv_presets"
    assert exact_recs[0]["alert_id_collision"] is False

    colliding_recs = [r for r in res["records"] if r["alert_id"] == "collide-soxl"]
    assert len(colliding_recs) == 2
    assert all(r["alert_id_collision"] is True for r in colliding_recs)
    assert {Decimal(r["entry_price"]) for r in colliding_recs} == {
        Decimal("30.0000"),
        Decimal("34.0000"),
    }

    # Wave 55B: Append-only integer-ns SIP forward-snapshot recorder, auto-discovery,
    # CLI --write-forward-snapshots, and fail-closed holdout/lookahead/symlink hygiene.
    live_dir = tmp_path / "live_manifests"
    live_pack = live_dir / "tv_sota_pack"
    live_pack.mkdir(parents=True)
    alert_ts_1 = datetime(2026, 12, 17, 14, 30, 0, tzinfo=UTC)
    alert_ts_2 = datetime(2026, 12, 17, 14, 35, 0, tzinfo=UTC)
    (live_pack / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "w55b-nvda",
                        "symbol": "NVDA",
                        "side": "BUY",
                        "trigger_price": 136.0,
                        "stop_price": 134.5,
                        "staged_at_utc": alert_ts_1.isoformat(),
                    },
                    {
                        "alert_id": "w55b-lime",
                        "symbol": "LIME",
                        "side": "BUY",
                        "trigger_price": 16.0,
                        "stop_price": 15.5,
                        "staged_at_utc": alert_ts_2.isoformat(),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    gen_live = datetime(2026, 12, 17, 16, 15, 0, tzinfo=UTC)

    # Before writing forward_snapshots.jsonl, usable_denominator == 0.
    m_before = run_monitor_from_manifest_dir(
        manifest_dir=live_dir,
        generated_at_utc=gen_live,
    )
    assert m_before["usable_denominator"] == 0
    assert m_before["source_provenance"]["forward_snapshots_file"]["present"] is False

    default_jsonl = live_pack / DEFAULT_FORWARD_SNAPSHOTS_FILENAME
    t_pre = alert_ts_1 - timedelta(minutes=2)
    t_plus_5 = alert_ts_1 + timedelta(minutes=5)
    t_plus_15 = alert_ts_1 + timedelta(minutes=15)
    ns_plus_5 = int(t_plus_5.timestamp()) * 1_000_000_000
    ns_plus_15 = int(t_plus_15.timestamp()) * 1_000_000_000 + 123_456_789

    # Fail-closed rejections MUST happen before creating default_jsonl:
    bad_inputs: list[tuple[dict[str, Any], type[Exception]]] = [
        (
            {"symbol": "NVDA", "eval_ts_utc": "2026-10-05T15:00:00+00:00", "price": "136.5"},
            HoldoutLeakageError,
        ),
        (
            {"symbol": "NVDA", "eval_ts_utc": "2026-10-16T02:00:00+00:00", "price": "136.5"},
            HoldoutLeakageError,
        ),
        (
            {"symbol": "NVDA", "eval_ts_utc": "2026-12-17T14:35:00", "price": "136.5"},
            CausalGuardViolationError,
        ),
        (
            {"symbol": "NVDA", "eval_ts_utc": "not-a-timestamp", "price": "136.5"},
            CausalGuardViolationError,
        ),
        (
            {"symbol": "NVDA", "eval_ts_utc": 1797518100.5, "price": "136.5"},
            CausalGuardViolationError,
        ),
        (
            {"symbol": "NVDA", "eval_ts_utc": 1797518100, "price": "136.5"},
            CausalGuardViolationError,
        ),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": t_plus_5.isoformat(),
                "eval_ts_ns": ns_plus_5 + 1,
                "price": "136.5",
            },
            CausalGuardViolationError,
        ),
        ({"symbol": "NVDA", "eval_ts_utc": t_plus_5.isoformat(), "price": "0"}, ValueError),
        ({"symbol": "NVDA", "eval_ts_utc": t_plus_5.isoformat(), "price": "NaN"}, ValueError),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": t_plus_5.isoformat(),
                "price": "136.5",
                "bid": "136.6",
                "ask": "136.4",
            },
            CausalGuardViolationError,
        ),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": "2026-12-17t15:00:00.000000001Z",
                "eval_ts_ns": 1797519600000000000,
                "price": "136.5",
            },
            CausalGuardViolationError,
        ),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": "2026-12-17T15:00:00,000000001Z",
                "eval_ts_ns": 1797519600000000000,
                "price": "136.5",
            },
            CausalGuardViolationError,
        ),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": t_plus_5.isoformat(),
                "price": "136.5",
                "paper_only": False,
            },
            CausalGuardViolationError,
        ),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": t_plus_5.isoformat(),
                "price": "136.5",
                "order_eligible": True,
            },
            CausalGuardViolationError,
        ),
        (
            {
                "symbol": "NVDA",
                "eval_ts_utc": t_plus_5.isoformat(),
                "price": "136.5",
                "live_execution_enabled": True,
            },
            CausalGuardViolationError,
        ),
    ]
    for bad_rec, exc_cls in bad_inputs:
        with pytest.raises(exc_cls):
            append_forward_snapshot_records(records=[bad_rec], out_path=default_jsonl)
    assert not default_jsonl.exists()

    # Pre-existing sealed-holdout row in out_path is also refused fail-closed.
    poisoned_holdout = tmp_path / "poisoned_holdout.jsonl"
    poisoned_holdout.write_text(
        json.dumps({"symbol": "NVDA", "eval_ts_utc": "2026-10-05T15:00:00Z", "price": "100"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(HoldoutLeakageError):
        append_forward_snapshot_records(
            records=[{"symbol": "NVDA", "eval_ts_utc": t_plus_5.isoformat(), "price": "136.5"}],
            out_path=poisoned_holdout,
        )

    # Lowercase-t and comma-fractional 1ns timestamps preserve exact 1ns precision.
    ns_1_probe = tmp_path / "ns_1_probe.jsonl"
    ns_1_summary = append_forward_snapshot_records(
        records=[
            {
                "symbol": "NVDA",
                "eval_ts_utc": "2026-12-17t15:00:00,000000001Z",
                "eval_ts_ns": 1797519600000000001,
                "price": "136.5",
            }
        ],
        out_path=ns_1_probe,
    )
    assert ns_1_summary["written_count"] == 1
    written_row = json.loads(ns_1_probe.read_text(encoding="utf-8").strip())
    assert written_row["eval_ts_ns"] == 1797519600000000001

    # Symlink / O_NOFOLLOW hygiene rejects both symlinked file and symlinked parent dir.
    real_target = tmp_path / "real_target.jsonl"
    real_target.write_text("", encoding="utf-8")
    symlink_file = tmp_path / "symlink_fwd.jsonl"
    symlink_file.symlink_to(real_target)
    with pytest.raises(CausalGuardViolationError, match="symlink"):
        append_forward_snapshot_records(
            records=[{"symbol": "NVDA", "eval_ts_utc": t_plus_5.isoformat(), "price": "137.0"}],
            out_path=symlink_file,
        )
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    symlink_dir = tmp_path / "symlink_dir"
    symlink_dir.symlink_to(real_dir)
    with pytest.raises(CausalGuardViolationError, match="symlink"):
        append_forward_snapshot_records(
            records=[{"symbol": "NVDA", "eval_ts_utc": t_plus_5.isoformat(), "price": "137.0"}],
            out_path=symlink_dir / "child.jsonl",
        )

    # First append: pre-alert lookahead observation + +5m causal bar + +15m ns-exact quote.
    summary_1 = append_forward_snapshot_records(
        records=[
            {
                "symbol": "NVDA",
                "eval_ts_utc": t_pre.isoformat(),
                "price": "130.00",
                "source": "alpaca_sip",
            },
            {
                "symbol": "NVDA",
                "bar_open_ts_utc": alert_ts_1.isoformat(),
                "eval_ts_utc": t_plus_5.isoformat(),
                "eval_ts_ns": ns_plus_5,
                "open": "136.05",
                "high": "138.20",
                "low": "135.80",
                "price": "138.00",
                "bid": "137.98",
                "ask": "138.02",
                "bar_interval_sec": 300,
                "source": "alpaca_sip",
            },
            {
                "symbol": "LIME",
                "eval_ts_ns": ns_plus_15,
                "price": "16.80",
                "bid": "16.79",
                "ask": "16.81",
                "source": "alpaca_sip",
            },
        ],
        out_path=default_jsonl,
    )
    assert summary_1["schema_version"] == FORWARD_SNAPSHOT_RECORD_SCHEMA
    assert summary_1["written_count"] == 3
    assert summary_1["total_records_after"] == 3
    assert summary_1["paper_only"] is True
    assert summary_1["order_eligible"] is False
    assert summary_1["live_execution_enabled"] is False
    assert summary_1["holdout_rows_opened"] == 0
    assert summary_1["risk_kernel_immutable_verified"] is True

    # Second append via CLI --write-forward-snapshots (1 exact duplicate + 1 new +15m NVDA bar).
    cli_batch = tmp_path / "cli_batch.json"
    cli_batch.write_text(
        json.dumps(
            [
                {
                    "symbol": "LIME",
                    "eval_ts_ns": ns_plus_15,
                    "price": "16.80",
                    "bid": "16.79",
                    "ask": "16.81",
                    "source": "alpaca_sip",
                },
                {
                    "symbol": "NVDA",
                    "bar_open_ts_utc": (alert_ts_1 + timedelta(minutes=10)).isoformat(),
                    "eval_ts_utc": (alert_ts_1 + timedelta(minutes=15)).isoformat(),
                    "open": "138.00",
                    "high": "140.50",
                    "low": "137.90",
                    "price": "140.20",
                    "bar_interval_sec": 300,
                    "source": "alpaca_sip",
                },
            ]
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{repo_src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_src
    proc_w = subprocess.run(
        [
            sys.executable,
            "-O",
            "-m",
            "tier0_sota.tv.post_alert_performance_monitor",
            "--write-forward-snapshots",
            str(default_jsonl),
            "--snapshot-input",
            str(cli_batch),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc_w.returncode == 0, proc_w.stderr
    cli_summary = json.loads(proc_w.stdout)
    assert cli_summary["existing_count"] == 3
    assert cli_summary["skipped_duplicate_count"] == 1
    assert cli_summary["written_count"] == 1
    assert cli_summary["total_records_after"] == 4
    assert cli_summary["paper_only"] is True
    assert cli_summary["order_eligible"] is False

    # Omitting forward_snapshots_path auto-discovers forward_snapshots.jsonl (0 -> 2 mature).
    m_after = run_monitor_from_manifest_dir(
        manifest_dir=live_dir,
        generated_at_utc=gen_live,
    )
    assert m_after["holdout_rows_opened"] == 0
    assert m_after["source_provenance"]["forward_snapshots_file"]["present"] is True
    assert m_after["source_provenance"]["forward_snapshots_file"]["auto_discovered"] is True
    assert m_after["source_provenance"]["forward_snapshots_file"]["snapshots_loaded"] == 4
    assert m_after["usable_denominator"] == 2
    assert m_after["causal_rejected_bar_observations_count"] >= 1
    assert m_after["denominator_audit"]["causal_rejected_snapshot_observations_count"] >= 1
    assert verify_manifest_sha256(m_after) is True
    by_live_id = {r["alert_id"]: r for r in m_after["records"]}
    assert by_live_id["w55b-nvda"]["classification"] == "TRUE_EARLY_META_TREND"
    assert by_live_id["w55b-lime"]["classification"] in {
        "TRUE_EARLY_META_TREND",
        "EXTENDED_ENTRY_WINNER",
    }

    # W77 ocr Fix 1: 16-digit microsecond epochs can never masquerade as nanoseconds.
    ns_eval = 1797519600000000000  # 2026-12-17T15:00:00Z
    eval_expected = datetime(2026, 12, 17, 15, 0, 0, tzinfo=UTC)
    for us_like in (ns_eval // 1_000, 999_999_999_999_999_999):
        with pytest.raises(CausalGuardViolationError, match="nanosecond"):
            pam._parse_exact_utc_dt_and_ns(us_like, field_name="eval_ts_utc")
        with pytest.raises(CausalGuardViolationError, match="nanosecond"):
            pam._parse_exact_utc_dt_and_ns(None, field_name="eval_ts_utc", explicit_ns=us_like)
    with pytest.raises(CausalGuardViolationError):
        append_forward_snapshot_records(
            records=[{"symbol": "NVDA", "eval_ts_ns": ns_eval // 1_000, "price": "136.5"}],
            out_path=tmp_path / "us_epoch_probe.jsonl",
        )
    assert not (tmp_path / "us_epoch_probe.jsonl").exists()

    # W77 ocr Fix 2: O_NOFOLLOW reader opens the expanded path, never a literal "~".
    home_probe = tmp_path / "home_probe"
    home_probe.mkdir()
    (home_probe / "tilde.json").write_bytes(b"[]")
    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(home_probe))
        tilde_bytes = pam._read_regular_file_bytes_nofollow(
            Path("~/tilde.json"), field_name="tilde_probe"
        )
    assert tilde_bytes == b"[]"

    # W77 ocr Fix 3: eval_ts_ns / bar_open_ts_ns / int-ns rows route through the exact parser.
    ns_only_jsonl = tmp_path / "ns_only_fields.jsonl"
    ns_only_rows: list[dict[str, Any]] = [
        {"symbol": "NVDA", "eval_ts_ns": ns_eval + 7, "price": "140.10"},
        {"symbol": "NVDA", "eval_ts_utc": ns_eval, "price": "140.20"},
        {
            "symbol": "NVDA",
            "eval_ts_utc": "2026-12-17T15:00:00Z",
            "bar_open_ts_ns": ns_eval - 300 * 1_000_000_000,
            "open": "139.00",
            "high": "140.50",
            "low": "138.90",
            "price": "140.30",
        },
        {"symbol": "NVDA", "eval_ts_utc": ns_eval // 1_000_000, "price": "140.40"},
        {"symbol": "NVDA", "eval_ts_ns": ns_eval // 1_000, "price": "140.50"},
    ]
    ns_only_jsonl.write_text("".join(json.dumps(r) + "\n" for r in ns_only_rows), encoding="utf-8")
    ns_snaps, ns_meta = pam._load_forward_snapshots_with_meta(ns_only_jsonl)
    assert ns_meta["snapshots_loaded"] == 3 and ns_meta["skipped_malformed_rows"] == 2
    assert [s.eval_ts_utc for s in ns_snaps] == [eval_expected] * 3
    assert ns_snaps[0].bar_open_ts_utc is None
    assert ns_snaps[2].bar_open_ts_utc == eval_expected - timedelta(minutes=5)

    # W77 ocr Fix 4: multi-line JSONL on stdin (first char "{") parses line-by-line fail-closed.
    stdin_out = tmp_path / "stdin_forward_snapshots.jsonl"
    stdin_jsonl = "".join(
        json.dumps(r) + "\n"
        for r in (
            {"symbol": "NVDA", "eval_ts_ns": ns_eval, "price": "140.60", "source": "alpaca_sip"},
            {"symbol": "LIME", "eval_ts_utc": "2026-12-17T15:00:00Z", "price": "16.90"},
        )
    )
    stdin_cmd = [
        sys.executable,
        "-O",
        "-m",
        "tier0_sota.tv.post_alert_performance_monitor",
        "--write-forward-snapshots",
        str(stdin_out),
    ]
    proc_stdin = subprocess.run(
        stdin_cmd, input=stdin_jsonl, capture_output=True, text=True, check=False, env=env
    )
    assert proc_stdin.returncode == 0, proc_stdin.stderr
    assert json.loads(proc_stdin.stdout)["written_count"] == 2
    for bad_stdin, bad_match in (
        (stdin_jsonl + "{not json}\n", "malformed JSON"),
        (stdin_jsonl + "[1, 2]\n", "must be a JSON object"),
        ("42", "JSON object, array"),
    ):
        proc_bad = subprocess.run(
            stdin_cmd, input=bad_stdin, capture_output=True, text=True, check=False, env=env
        )
        assert proc_bad.returncode != 0 and bad_match in proc_bad.stderr, proc_bad.stderr
    assert len(stdin_out.read_text(encoding="utf-8").splitlines()) == 2


def test_movers_manifest_deduplicates_symbol_and_blocks_post_alert_context(tmp_path: Path) -> None:
    """P0-1 & P1-6: Post-alert / unstamped mover fields never leak onto earlier alerts."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "dup-sec-1",
                        "symbol": "FRVO",
                        "side": "BUY",
                        "trigger_price": 15.0,
                        "stop_price": 14.7,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:43+00:00",
                "entries": [
                    {
                        "symbol": "FRVO",
                        "last_price": 15.80,
                        "bar_close_utc": "2026-12-16T15:00:00+00:00",
                    }
                ],
                "early_stage_ignition_movers": [
                    {
                        "symbol": "FRVO",
                        "last_price": 15.80,
                        "early_ignition_detected": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert manifest["usable_denominator"] == 1
    assert (
        manifest["source_provenance"]["live_whole_market_movers_manifest"][
            "unstamped_price_rows_rejected"
        ]
        == 1
    )
    rec = manifest["records"][0]
    assert rec["forward_bars_evaluated"] == 1
    assert rec["eval_ts_utc"] == "2026-12-16T15:00:00+00:00"
    assert rec["early_ignition_detected"] is None
    assert rec["mover_context_status"] == "OMITTED_POST_ALERT_LOOKAHEAD"


def test_p0_1_post_alert_mover_context_never_leaks_lookahead(tmp_path: Path) -> None:
    """P0-1 regression: post-alert mover surge cannot mislabel winner or suppress chase check."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    # 1) Exact Opus 5.5 P0-1 repro: GGR staged 14:35 entry 1.40 stop 1.35; 15:00 mover +50% @ 2.10
    # 2) Reverse leak repro: Track 1 alert with alert-native daily_change_pct=30 must NOT have
    #    a later 15:00 mover's early_ignition_detected=True suppress its extended_chase flag!
    # 3) Point-in-time causal context: pre-alert 14:34 mover obs <= 14:35 IS causally attached.
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "ggr-early-winner",
                        "symbol": "GGR",
                        "side": "BUY",
                        "trigger_price": 1.40,
                        "stop_price": 1.35,
                        "staged_at_utc": "2026-12-16T14:35:00+00:00",
                    },
                    {
                        "alert_id": "rev-leak-t1",
                        "symbol": "AVGO",
                        "side": "BUY",
                        "trigger_price": 200.0,
                        "stop_price": 197.0,
                        "staged_at_utc": "2026-12-16T14:35:00+00:00",
                        "daily_change_pct": 30.0,
                        "liquidity_tier": "FLAGSHIP_LIQUID",
                        "is_flagship_liquid": True,
                    },
                    {
                        "alert_id": "causal-ctx-ok",
                        "symbol": "TSM",
                        "side": "BUY",
                        "trigger_price": 150.0,
                        "stop_price": 148.0,
                        "staged_at_utc": "2026-12-16T14:35:00+00:00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:05+00:00",
                "entries": [
                    {
                        "symbol": "GGR",
                        "last_price": 2.10,
                        "daily_change_pct": 50.0,
                        "stage": "ACTIVE_EXTREME_EXPANSION",
                        "price_tier": "SMALLCAP_EARLY_1_TO_10",
                        "liquidity_tier": "SMALLCAP_EARLY_1_TO_10",
                        "dollar_vol": 20000000.0,
                        "bar_close_utc": "2026-12-16T15:00:00+00:00",
                    },
                    {
                        "symbol": "AVGO",
                        "last_price": 195.0,
                        "early_ignition_detected": True,
                        "bar_close_utc": "2026-12-16T15:00:00+00:00",
                    },
                    # Pre-alert 14:34 observation for TSM (strictly <= 14:35 alert_ts_utc)
                    {
                        "symbol": "TSM",
                        "last_price": 149.8,
                        "stage": "EARLY_STAGE_IGNITION",
                        "daily_change_pct": 4.2,
                        "early_ignition_detected": True,
                        "liquidity_tier": "FLAGSHIP_LIQUID",
                        "dollar_vol": 500000000.0,
                        "bar_close_utc": "2026-12-16T14:34:00+00:00",
                    },
                ],
                "full_market_top_movers": [
                    # Post-alert 15:00 obs for TSM (> 14:35 -> forward quote, NOT alert context!)
                    {
                        "symbol": "TSM",
                        "last_price": 154.0,
                        "stage": "PARABOLIC_CLIMAX_SURGE",
                        "daily_change_pct": 42.0,
                        "bar_close_utc": "2026-12-16T15:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}

    ggr = by_id["ggr-early-winner"]
    assert ggr["mover_context_status"] == "OMITTED_POST_ALERT_LOOKAHEAD"
    assert ggr["stage"] is None
    assert ggr["daily_change_pct"] is None
    assert ggr["extended_chase_entry"] is False
    assert Decimal(ggr["gross_bps"]) == Decimal("5000.0000")
    assert ggr["classification"] == "TRUE_EARLY_META_TREND"

    avgo = by_id["rev-leak-t1"]
    assert avgo["early_ignition_detected"] is None
    assert avgo["extended_chase_entry"] is True
    assert avgo["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    tsm = by_id["causal-ctx-ok"]
    assert tsm["mover_context_status"] == "ATTACHED_CAUSAL_WITH_LATER_OMITTED"
    assert tsm["stage"] == "EARLY_STAGE_IGNITION"
    assert Decimal(tsm["daily_change_pct"]) == Decimal("4.2000")
    assert tsm["early_ignition_detected"] is True
    assert tsm["extended_chase_entry"] is False
    assert tsm["causal_rejected_bars_count"] == 1  # 14:34 mover bar rejected as forward quote
    assert tsm["classification"] == "TRUE_EARLY_META_TREND"


def test_p1_2_stop_aware_aggregates_and_gap_through_stop_fills() -> None:
    """P1-2 & P2-1: Stop-aware realized metrics feed means/quarantine and honor gap fills."""
    a_point_gap = _alert(
        alert_id="gap-point-long",
        symbol="GAP1",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("98.50"),
    )
    a_ohlc_gap = _alert(
        alert_id="gap-ohlc-long",
        symbol="GAP2",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("98.50"),
    )
    a_short_gap = _alert(
        alert_id="gap-ohlc-short",
        symbol="GAP3",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
    )
    snaps = [
        # Point snapshot gaps through 98.50 stop to 90.00 -> fills at 90.00 (-1000 bps)
        _snap(symbol="GAP1", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("90.00")),
        # Bar 2 bounces to 110 -> realized return must STAY -1000 bps!
        _snap(symbol="GAP1", eval_ts_utc=BASE_TS + timedelta(minutes=4), price=Decimal("110.00")),
        # OHLC bar opens at 95.00 (< 98.50 stop) -> fills at open 95.00 (-500 bps)
        _snap(
            symbol="GAP2",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
            open=Decimal("95.00"),
            high=Decimal("99.50"),
            low=Decimal("94.00"),
            price=Decimal("99.00"),
        ),
        # SHORT OHLC bar opens at 103.00 (> 101.00 stop) -> fills at open 103.00 (-300 bps)
        _snap(
            symbol="GAP3",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
            open=Decimal("103.00"),
            high=Decimal("104.00"),
            low=Decimal("100.00"),
            price=Decimal("100.50"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[a_point_gap, a_ohlc_gap, a_short_gap],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert Decimal(by_id["gap-point-long"]["gross_bps"]) == Decimal("-1000.0000")
    assert Decimal(by_id["gap-point-long"]["net_bps"]) == Decimal("-1000.0000")
    assert Decimal(by_id["gap-point-long"]["mark_to_horizon_net_bps"]) == Decimal("1000.0000")
    assert Decimal(by_id["gap-ohlc-long"]["gross_bps"]) == Decimal("-500.0000")
    assert Decimal(by_id["gap-ohlc-short"]["gross_bps"]) == Decimal("-300.0000")
    # Portfolio mean_net_bps = (-1000 - 500 - 300) / 3 = -600 bps (stop-aware, NOT post-stop bounce)
    assert Decimal(manifest["portfolio_metrics"]["mean_net_bps"]) == Decimal("-600.0000")


def test_p1_3_same_bar_arm_and_reverse_exact_boundaries_and_t1_floor() -> None:
    """P1-3 & P2-2: Same-bar arm-and-reverse locks exit; exact boundaries & T1 BE floor hold."""
    # 1) Exact Opus 5.5 P1-3 repro (1 bar vs 2 bars must yield identical +235 bps T4 exit)
    alert_1bar = _alert(
        alert_id="samebar-1",
        symbol="SBR1",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    alert_2bar = _alert(
        alert_id="samebar-2",
        symbol="SBR2",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    # 2) SHORT same-bar arm-and-reverse (L=97 arms T4 lock 97.65, C=100.4 reverses)
    alert_short_sbr = _alert(
        alert_id="samebar-short",
        symbol="SBR3",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
    )
    # 3) Exact T1 boundary closing AT its high (+10 bps) must arm T1 WITHOUT false stop-out
    alert_exact_t1 = _alert(
        alert_id="exact-t1",
        symbol="EX1",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    # 4) P2-2 tight stop (15 bps): jump to +16 bps arms T2 floored at T1 BE (+10 bps > 8 bps cost)
    alert_tight = _alert(
        alert_id="tight-t2-floor",
        symbol="TIGHT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.85"),
    )

    snaps = [
        _snap(
            symbol="SBR1",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            bar_open_ts_utc=BASE_TS,
            high=Decimal("103.00"),
            low=Decimal("99.50"),
            price=Decimal("99.60"),
        ),
        _snap(
            symbol="SBR2",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            bar_open_ts_utc=BASE_TS,
            high=Decimal("103.00"),
            low=Decimal("99.50"),
            price=Decimal("99.60"),
        ),
        _snap(
            symbol="SBR2",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            price=Decimal("99.60"),
        ),
        _snap(
            symbol="SBR3",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            bar_open_ts_utc=BASE_TS,
            high=Decimal("100.50"),
            low=Decimal("97.00"),
            price=Decimal("100.40"),
        ),
        _snap(
            symbol="EX1",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            price=Decimal("100.10"),
        ),
        _snap(
            symbol="TIGHT",
            eval_ts_utc=BASE_TS + timedelta(minutes=1),
            bar_open_ts_utc=BASE_TS,
            high=Decimal("100.16"),
            low=Decimal("100.00"),
            price=Decimal("100.05"),
        ),
    ]

    m_zero = build_post_alert_performance_manifest(
        alerts=[alert_1bar, alert_2bar, alert_short_sbr, alert_exact_t1],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in m_zero["records"]}
    for aid in ("samebar-1", "samebar-2", "samebar-short"):
        rec = by_id[aid]
        assert rec["highest_lossless_tier_reached"] == "T4_3R_CLIMAX_REV"
        assert rec["stopped_out"] is True
        assert Decimal(rec["gross_bps"]) == Decimal("235.0000")
        assert Decimal(rec["net_bps"]) == Decimal("235.0000")
        assert Decimal(rec["r_multiple"]) == Decimal("2.3500")
        assert rec["classification"] == "TRUE_EARLY_META_TREND"

    assert by_id["exact-t1"]["highest_lossless_tier_reached"] == "T1_BE_10BP"
    assert by_id["exact-t1"]["stopped_out"] is False
    assert Decimal(by_id["exact-t1"]["gross_bps"]) == Decimal("10.0000")

    # P2-2 check with default 4 bps/side (8 bps roundtrip) cost
    m_tight = build_post_alert_performance_manifest(
        alerts=[alert_tight],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    tight_rec = m_tight["records"][0]
    assert tight_rec["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"
    assert tight_rec["stopped_out"] is True
    assert Decimal(tight_rec["gross_bps"]) == Decimal("10.0000")
    assert Decimal(tight_rec["net_bps"]) == Decimal("2.0000")


def test_p1_4_profitable_extended_entry_distinguished_from_chase_trap() -> None:
    """P1-4 regression: peak_confirmed winner (+2.92R) is EXTENDED_ENTRY_WINNER, never a trap."""
    win_ext = _alert(
        alert_id="ext-win",
        symbol="WINX",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        peak_confirmed=True,
    )
    flat_ext = _alert(
        alert_id="ext-flat",
        symbol="FLTX",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        peak_confirmed=True,
    )
    lose_ext = _alert(
        alert_id="ext-lose",
        symbol="LOSX",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        peak_confirmed=True,
    )
    snaps = [
        _snap(symbol="WINX", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("103.00")),
        _snap(symbol="FLTX", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("100.20")),
        _snap(symbol="LOSX", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("98.50")),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[win_ext, flat_ext, lose_ext],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert by_id["ext-win"]["extended_chase_entry"] is True
    assert Decimal(by_id["ext-win"]["r_multiple"]) == Decimal("2.9200")
    assert by_id["ext-win"]["classification"] == "EXTENDED_ENTRY_WINNER"
    assert by_id["ext-flat"]["classification"] == "FALSE_ALARM_NOISE"
    assert by_id["ext-lose"]["classification"] == "POST_INCENTIVE_CHASE_TRAP"
    assert Decimal(manifest["compounding_tuning_signals"]["chase_trap_rate"]) == Decimal("0.3333")


def test_p1_5_horizon_window_min_max_and_future_clock_enforcement() -> None:
    """P1-5 regression: enforces min/max horizon bounds and rejects future-clock timestamps."""
    immature = _alert(
        alert_id="immature-1s",
        symbol="IMM",
        alert_ts_utc=datetime(2026, 12, 16, 14, 59, 59, tzinfo=UTC),
    )
    expired = _alert(
        alert_id="old-archived",
        symbol="OLD",
        alert_ts_utc=datetime(2026, 10, 1, 14, 30, 0, tzinfo=UTC),
    )
    capped = _alert(
        alert_id="capped-window",
        symbol="CAP",
        alert_ts_utc=BASE_TS,
    )
    future_snap_alert = _alert(
        alert_id="future-snap",
        symbol="FUTS",
        alert_ts_utc=BASE_TS,
    )
    future_alert = _alert(
        alert_id="future-alert",
        symbol="FUTA",
        alert_ts_utc=FIXED_GENERATED_AT + timedelta(minutes=5),
    )

    snaps = [
        _snap(
            symbol="IMM",
            eval_ts_utc=datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC),
            price=Decimal("100.00"),
        ),
        _snap(
            symbol="OLD",
            eval_ts_utc=datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC),
            price=Decimal("150.00"),
        ),
        _snap(
            symbol="CAP",
            eval_ts_utc=BASE_TS + timedelta(minutes=10),
            price=Decimal("102.00"),
        ),
        _snap(
            symbol="CAP",
            eval_ts_utc=BASE_TS + timedelta(minutes=75),  # > 3600s max horizon, <= generated_at_utc
            price=Decimal("180.00"),
        ),
        _snap(
            symbol="FUTS",
            eval_ts_utc=FIXED_GENERATED_AT + timedelta(minutes=1),  # > generated_at_utc -> rejected
            price=Decimal("110.00"),
        ),
    ]

    manifest = build_post_alert_performance_manifest(
        alerts=[immature, expired, capped, future_snap_alert, future_alert],
        forward_snapshots=snaps,
        min_horizon_sec=60,
        max_horizon_sec=3600,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert by_id["immature-1s"]["classification"] == "PENDING_OUTCOME"
    assert by_id["immature-1s"]["pending_reason"] == "IMMATURE_HORIZON_BELOW_MIN_SEC"
    assert by_id["old-archived"]["classification"] == "PENDING_OUTCOME"
    assert by_id["old-archived"]["pending_reason"] == "HORIZON_EXPIRED_NO_IN_WINDOW_QUOTE"
    assert by_id["capped-window"]["classification"] == "TRUE_EARLY_META_TREND"
    assert Decimal(by_id["capped-window"]["eval_price"]) == Decimal("102.0000")
    assert by_id["capped-window"]["over_horizon_bars_excluded_count"] == 1
    assert by_id["future-snap"]["causal_rejected"] is True
    assert (
        by_id["future-snap"]["pending_reason"]
        == "FUTURE_CLOCK_SNAPSHOT_REJECTED_NO_FORWARD_HORIZON"
    )
    assert by_id["future-alert"]["causal_rejected"] is True
    assert by_id["future-alert"]["pending_reason"] == "FUTURE_ALERT_TIMESTAMP_AFTER_GENERATED_AT"

    audit = manifest["denominator_audit"]
    assert audit["usable_denominator"] == 1
    assert audit["missing_horizon_count"] == 2
    assert audit["immature_horizon_count"] == 1
    assert audit["expired_horizon_count"] == 1
    assert audit["causal_rejected_alerts_count"] == 2
    assert audit["identity_holds"] is True


def test_p1_6_unstamped_mover_prices_and_bad_mover_rows_fail_closed(tmp_path: Path) -> None:
    """P1-6 & P2-6: Unstamped mover prices do not inherit generated_at_utc; bad rows quarantine."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "late-alert",
                        "symbol": "STALE",
                        "side": "BUY",
                        "trigger_price": 10.0,
                        "stop_price": 9.8,
                        "staged_at_utc": "2026-12-16T14:59:00+00:00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:00+00:00",
                "full_market_top_movers": [
                    # Unstamped price row -> MUST NOT inherit 15:00 generated_at_utc!
                    {"symbol": "STALE", "last_price": 11.50},
                    # Malformed price row (0.0) -> quarantined without aborting the run!
                    {"symbol": "BAD0", "last_price": 0.0, "bar_close_utc": "2026-12-16T15:00:00Z"},
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert manifest["usable_denominator"] == 0
    assert manifest["missing_horizon_count"] == 1
    assert manifest["records"][0]["pending_reason"] == "MISSING_FORWARD_HORIZON_QUOTE"
    movers_meta = manifest["source_provenance"]["live_whole_market_movers_manifest"]
    assert movers_meta["unstamped_price_rows_rejected"] == 1
    assert movers_meta["malformed_rows_quarantined"] == 1
    assert manifest["ingestion_degraded"] is True
    assert any("MOVERS_MALFORMED_ROWS_QUARANTINED" in r for r in manifest["degraded_reasons"])


def test_p1_7_straddling_and_unbounded_ohlc_bars_clipped_to_close_only(tmp_path: Path) -> None:
    """P1-7 regression: straddling or start-unbounded OHLC bars clip fail-closed to close."""
    alert_ts = datetime(2026, 12, 16, 14, 34, 0, tzinfo=UTC)
    alert_straddle = _alert(
        alert_id="straddle-1",
        symbol="STRD",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    alert_unbounded = _alert(
        alert_id="unbounded-1",
        symbol="UNBD",
        alert_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )

    # 14:30-14:35 bar straddles 14:34 alert: pre-alert low=98.5 & high=105 must NOT leak
    straddling_bar = ForwardPriceSnapshot(
        symbol="STRD",
        bar_open_ts_utc=datetime(2026, 12, 16, 14, 30, 0, tzinfo=UTC),
        eval_ts_utc=datetime(2026, 12, 16, 14, 35, 0, tzinfo=UTC),
        open=Decimal("99.50"),
        high=Decimal("105.00"),
        low=Decimal("98.50"),
        price=Decimal("100.20"),
    )
    # Subsequent bar 14:35-14:40 starts strictly >= 14:34 -> full OHLC IS used
    post_bar = ForwardPriceSnapshot(
        symbol="STRD",
        bar_interval_sec=300,
        eval_ts_utc=datetime(2026, 12, 16, 14, 40, 0, tzinfo=UTC),
        open=Decimal("100.20"),
        high=Decimal("101.20"),
        low=Decimal("100.15"),
        price=Decimal("101.10"),
    )
    # OHLC bar with unknown bar_open_ts_utc -> clipped fail-closed to close 100.20
    unbounded_bar = ForwardPriceSnapshot(
        symbol="UNBD",
        eval_ts_utc=datetime(2026, 12, 16, 14, 35, 0, tzinfo=UTC),
        open=Decimal("99.50"),
        high=Decimal("106.00"),
        low=Decimal("98.00"),
        price=Decimal("100.20"),
    )

    manifest = build_post_alert_performance_manifest(
        alerts=[alert_straddle, alert_unbounded],
        forward_snapshots=[straddling_bar, post_bar, unbounded_bar],
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}

    strd = by_id["straddle-1"]
    assert strd["stopped_out"] is False  # Pre-alert low 98.50 did NOT trigger false stop!
    assert strd["straddling_bars_clipped_count"] == 1
    assert Decimal(strd["mfe_bps"]) == Decimal("120.0000")  # From 14:35-14:40 high 101.20, NOT 105!
    assert Decimal(strd["mae_bps"]) == Decimal("0.0000")
    assert strd["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"

    unbd = by_id["unbounded-1"]
    assert unbd["stopped_out"] is False
    assert unbd["straddling_bars_clipped_count"] == 1
    assert Decimal(unbd["mfe_bps"]) == Decimal("20.0000")
    assert unbd["highest_lossless_tier_reached"] == "T1_BE_10BP"

    # Also verify load_forward_snapshots_file parses bar_open_ts_utc / bar_interval_sec cleanly
    fwd_file = tmp_path / "bars.json"
    fwd_file.write_text(
        json.dumps(
            [
                {
                    "symbol": "STRD",
                    "bar_close_utc": "2026-12-16T14:35:00+00:00",
                    "bar_interval_sec": 300,
                    "open": 99.5,
                    "high": 105.0,
                    "low": 98.5,
                    "close": 100.2,
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_forward_snapshots_file(fwd_file)
    assert len(loaded) == 1
    assert loaded[0].bar_open_ts_utc == datetime(2026, 12, 16, 14, 30, 0, tzinfo=UTC)


def test_p1_8_fail_closed_missing_side_invalid_stop_and_cloud_per_config_side(
    tmp_path: Path,
) -> None:
    """P1-8 regression: never guess side/stop; resolve cloud side strictly per matching config."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    # Missing side (short-like stop=101 > entry=100) -> MUST stay PENDING_OUTCOME!
                    {
                        "alert_id": "no-side-preset",
                        "symbol": "NSIDE",
                        "trigger_price": 100.0,
                        "stop_price": 101.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                    # Inverted stop for BUY -> MUST stay PENDING_OUTCOME (NEVER default 150bp)!
                    {
                        "alert_id": "bad-stop-preset",
                        "symbol": "BSTOP",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 101.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                    # Legitimate SHORT with omitted stop_price -> default Rule 6.12 +150bp (101.50)
                    {
                        "alert_id": "default-short-stop",
                        "symbol": "DSHRT",
                        "side": "SELL",
                        "trigger_price": 100.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # Cloud alerts with BOTH a SHORT config and a LONG config -> NO cross-leak!
    (pack_dir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps(
            {
                "alerts": [
                    {
                        "alert_id": 101,
                        "condition_type": "moving_down_percents",
                        "symbol": "WATCHLIST:1",
                    },
                    {
                        "alert_id": 202,
                        "condition_type": "moving_up_percents",
                        "symbol": "WATCHLIST:2",
                    },
                ],
                "recent_alert_log_events": [
                    {
                        "tv_alert_id": 202,
                        "fire_id": 1,
                        "symbol": "NASDAQ:CLONG",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "entry_price": 100.0,
                        "stop_price": 99.0,
                    },
                    {
                        "tv_alert_id": 101,
                        "fire_id": 2,
                        "symbol": "NASDAQ:CSHRT",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "entry_price": 100.0,
                        "stop_price": 101.0,
                    },
                    # No tv_alert_id and no side -> MUST NOT borrow SHORT from alert 101!
                    {
                        "fire_id": 3,
                        "symbol": "NASDAQ:CUNKN",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "entry_price": 100.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:00+00:00",
                "entries": [
                    {
                        "symbol": "NSIDE",
                        "last_price": 97.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                    {
                        "symbol": "BSTOP",
                        "last_price": 105.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                    {
                        "symbol": "DSHRT",
                        "last_price": 97.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                    {
                        "symbol": "CLONG",
                        "last_price": 102.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                    {
                        "symbol": "CSHRT",
                        "last_price": 98.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                    {
                        "symbol": "CUNKN",
                        "last_price": 97.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}

    assert by_id["no-side-preset"]["classification"] == "PENDING_OUTCOME"
    assert by_id["no-side-preset"]["pending_reason"] == "MISSING_ALERT_SIDE"
    assert by_id["no-side-preset"]["net_bps"] is None

    assert by_id["bad-stop-preset"]["classification"] == "PENDING_OUTCOME"
    assert by_id["bad-stop-preset"]["pending_reason"] == "INVALID_STOP_PRICE_GEOMETRY"
    assert by_id["bad-stop-preset"]["stop_source"] == "REJECTED_INVALID_STOP"
    assert Decimal(by_id["bad-stop-preset"]["rejected_stop_price"]) == Decimal("101.0000")
    assert by_id["bad-stop-preset"]["net_bps"] is None

    assert by_id["default-short-stop"]["stop_source"] == "DEFAULT_RULE612_150BP"
    assert Decimal(by_id["default-short-stop"]["stop_price"]) == Decimal("101.5000")
    assert by_id["default-short-stop"]["classification"] == "TRUE_EARLY_META_TREND"

    assert by_id["cloud_fire_1"]["side"] == "LONG"
    assert Decimal(by_id["cloud_fire_1"]["gross_bps"]) == Decimal("200.0000")
    assert by_id["cloud_fire_2"]["side"] == "SHORT"
    assert Decimal(by_id["cloud_fire_2"]["gross_bps"]) == Decimal("200.0000")
    assert by_id["cloud_fire_3"]["side"] is None
    assert by_id["cloud_fire_3"]["pending_reason"] == "MISSING_ALERT_SIDE"

    audit = manifest["denominator_audit"]
    assert audit["usable_denominator"] == 3
    assert audit["missing_side_count"] == 2
    assert audit["invalid_stop_geometry_count"] == 1
    assert audit["missing_horizon_count"] == 3
    assert audit["identity_holds"] is True


def test_p1_9_classify_track_honors_explicit_track1_and_track2_opportunity_track() -> None:
    """P1-9 regression: explicit TRACK_1_* opportunity_track overrides low-price heuristic."""
    low_px_track1 = AlertEventRecord(
        alert_id="t1-lowpx",
        symbol="F",
        side="LONG",
        alert_ts_utc=BASE_TS,
        entry_price=Decimal("12.00"),
        stop_price=Decimal("11.80"),
        opportunity_track="TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    )
    high_px_track2 = AlertEventRecord(
        alert_id="t2-highpx",
        symbol="SMCP",
        side="LONG",
        alert_ts_utc=BASE_TS,
        entry_price=Decimal("250.00"),
        stop_price=Decimal("245.00"),
        opportunity_track="TRACK_2_SMALL_CAP_EARLY_EXTREME",
    )
    assert classify_track(low_px_track1) == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert classify_track(high_px_track2) == TRACK_2_SMALL_CAP_EARLY_EXTREME

    # W49C: Fail-closed Track 1 routing aligned with canonical TRACK_1_MIN_PRICE_USD ($10)
    # and TRACK_1_MIN_DOLLAR_VOL_USD ($15M): missing/below-floor MUST route to Track 2!
    for px_val, dv_val, expected_trk in (
        (Decimal("50.00"), None, TRACK_2_SMALL_CAP_EARLY_EXTREME),
        (Decimal("250.00"), None, TRACK_2_SMALL_CAP_EARLY_EXTREME),
        (None, Decimal("100000000"), TRACK_2_SMALL_CAP_EARLY_EXTREME),
        (Decimal("9.99"), Decimal("100000000"), TRACK_2_SMALL_CAP_EARLY_EXTREME),
        (Decimal("50.00"), Decimal("14999999"), TRACK_2_SMALL_CAP_EARLY_EXTREME),
        (Decimal("10.00"), Decimal("15000000"), TRACK_1_TECHNICAL_SECTOR_MID_LARGE),
        (Decimal("50.00"), Decimal("15000000"), TRACK_1_TECHNICAL_SECTOR_MID_LARGE),
    ):
        probe = AlertEventRecord(
            alert_id="trk-probe",
            symbol="PRB",
            side="LONG",
            alert_ts_utc=BASE_TS,
            entry_price=px_val,
            stop_price=(px_val - Decimal("0.10")) if px_val is not None else None,
            dollar_vol=dv_val,
        )
        assert classify_track(probe) == expected_trk


def test_p1_10_cloud_alert_id_collision_and_skipped_malformed_rows_audited(
    tmp_path: Path,
) -> None:
    """P1-10 regression: skipped rows & cross-symbol alert_id collisions are 100% auditable."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    (pack_dir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps(
            {
                "recent_alert_log_events": [
                    {"fired_at": "2026-12-16T14:30:00Z"},  # missing symbol -> skipped
                    {"symbol": "NASDAQ:MSFT"},  # missing timestamp -> skipped
                    {
                        "alert_id": "shared-cloud-id",
                        "symbol": "NASDAQ:AAPL",
                        "side": "LONG",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "entry_price": 220.0,
                        "stop_price": 218.0,
                    },
                    {
                        "alert_id": "shared-cloud-id",
                        "symbol": "NASDAQ:NVDA",
                        "side": "LONG",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "entry_price": 120.0,
                        "stop_price": 118.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    ing = manifest["ingestion_audit"]
    assert ing["raw_source_rows_seen"] == 4
    assert ing["skipped_malformed_source_rows"] == 2
    assert ing["alerts_received_before_dedup"] == 2
    assert ing["exact_duplicates_deduplicated_count"] == 0
    assert ing["conflicting_alert_id_groups_count"] == 1
    assert ing["conflicting_alert_id_events_count"] == 1
    assert ing["total_alerts_ingested"] == 2
    assert ing["ingestion_identity_holds"] is True
    assert {r["symbol"] for r in manifest["records"]} == {"AAPL", "NVDA"}
    assert all(r["alert_id_collision"] is True for r in manifest["records"])
    assert manifest["ingestion_degraded"] is True


def test_p2_duckdb_archive_tied_timestamps_and_optuna_min_sample_size(tmp_path: Path) -> None:
    """Covers read-only DuckDB path, bad DB degraded flag, tied-ts determinism, Optuna min N."""
    manifest_dir = tmp_path / "duck_ok"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    db_path = pack_dir / "tv_half_auto_audit.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE tv_staged_presets (
                alert_id VARCHAR, symbol VARCHAR, side VARCHAR, session VARCHAR,
                trigger_price DOUBLE, stop_price DOUBLE, staged_at_utc VARCHAR,
                setup_archetype VARCHAR, rvol DOUBLE, darkpool_trf_ratio DOUBLE,
                hidden_volume_ratio DOUBLE, peak_confirmed BOOLEAN, status VARCHAR
            )
            """
        )
        con.execute(
            """
            INSERT INTO tv_staged_presets VALUES (
                'duck-1', 'NVDA', 'BUY', 'RTH', 100.0, 99.0,
                '2026-12-16T14:30:00+00:00', 'VCP_BREAKOUT', 2.5, 0.4, 0.3, FALSE, 'STAGED'
            )
            """
        )
    finally:
        con.close()

    # Tied timestamps in two reversed orders must yield the exact same manifest_sha256!
    ts = BASE_TS + timedelta(minutes=5)
    s_mov = ForwardPriceSnapshot(
        symbol="NVDA",
        eval_ts_utc=ts,
        price=Decimal("102.00"),
        source="live_whole_market_movers:entries",
    )
    s_fwd = ForwardPriceSnapshot(
        symbol="NVDA",
        eval_ts_utc=ts,
        price=Decimal("103.00"),
        source="forward_snapshots:bars.jsonl",
    )
    m_a = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        extra_forward_snapshots=[s_mov, s_fwd],
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_b = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        extra_forward_snapshots=[s_fwd, s_mov],
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_a["manifest_sha256"] == m_b["manifest_sha256"]
    assert m_a["usable_denominator"] == 1
    assert Decimal(m_a["records"][0]["eval_price"]) == Decimal("103.0000")
    assert m_a["source_provenance"]["staged_tv_presets_archive"]["source"] == (
        "tv_half_auto_audit.duckdb"
    )
    # 1 usable alert < default min_optuna_sample_size (3) -> optuna_ready is False
    assert m_a["compounding_tuning_signals"]["optuna_ready"] is False
    assert (
        m_a["compounding_tuning_signals"]["recommended_confirm_window_adjustment"]["direction"]
        == "HOLD_INSUFFICIENT_SAMPLE"
    )

    # Corrupted DuckDB surfaces top-level ingestion_degraded=True
    bad_dir = tmp_path / "duck_bad"
    bad_pack = bad_dir / "tv_sota_pack"
    bad_pack.mkdir(parents=True)
    (bad_pack / "tv_half_auto_audit.duckdb").write_bytes(b"not-a-valid-duckdb-file")
    m_bad = run_monitor_from_manifest_dir(
        manifest_dir=bad_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_bad["ingestion_degraded"] is True
    assert any("ARCHIVE_READ_ERROR" in r for r in m_bad["degraded_reasons"])


def test_reaudit_p1_1_overlapping_bar_quote_and_shared_close_extremes() -> None:
    """Re-audit P1-1 & P2-6: armed stops never apply retroactively to overlapping bar lows."""
    alert = _alert(
        alert_id="ovl-1",
        symbol="OVL",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    bar_5m = ForwardPriceSnapshot(
        symbol="OVL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("101.20"),
        low=Decimal("99.80"),
        price=Decimal("101.10"),
        source="forward_snapshots:bars.jsonl",
    )
    mid_quote = ForwardPriceSnapshot(
        symbol="OVL",
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        price=Decimal("101.10"),
        source="live_whole_market_movers:entries",
    )

    m_with_quote = build_post_alert_performance_manifest(
        alerts=[alert],
        forward_snapshots=[mid_quote, bar_5m],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_bar_only = build_post_alert_performance_manifest(
        alerts=[alert],
        forward_snapshots=[bar_5m],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_q = m_with_quote["records"][0]
    rec_b = m_bar_only["records"][0]
    assert rec_q["stopped_out"] is False
    assert Decimal(rec_q["net_bps"]) == Decimal("102.0000")
    assert rec_q["classification"] == "TRUE_EARLY_META_TREND"
    assert rec_q["net_bps"] == rec_b["net_bps"]
    assert rec_q["classification"] == rec_b["classification"]

    # Post-14:34 reversal closing below 100.45 lock DOES stop out at 100.45.
    bar_5m_rev = ForwardPriceSnapshot(
        symbol="OVL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("101.20"),
        low=Decimal("99.80"),
        price=Decimal("100.20"),
        source="forward_snapshots:bars.jsonl",
    )
    m_rev = build_post_alert_performance_manifest(
        alerts=[alert],
        forward_snapshots=[mid_quote, bar_5m_rev],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_rev = m_rev["records"][0]
    assert rec_rev["stopped_out"] is True
    assert Decimal(rec_rev["gross_bps"]) == Decimal("45.0000")
    assert Decimal(rec_rev["net_bps"]) == Decimal("37.0000")

    # Shared close time: wider 5m bar [14:30, 14:35] stop-out is NOT dropped by 1m [14:34, 14:35].
    a_shared = _alert(
        alert_id="shared-close",
        symbol="SHRD",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    wide_stop = ForwardPriceSnapshot(
        symbol="SHRD",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("101.50"),
        low=Decimal("98.50"),
        price=Decimal("101.20"),
    )
    narrow_clean = ForwardPriceSnapshot(
        symbol="SHRD",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.90"),
        high=Decimal("101.50"),
        low=Decimal("100.80"),
        price=Decimal("101.20"),
    )
    m_shared = build_post_alert_performance_manifest(
        alerts=[a_shared],
        forward_snapshots=[narrow_clean, wide_stop],
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_s = m_shared["records"][0]
    assert rec_s["stopped_out"] is True
    assert Decimal(rec_s["gross_bps"]) == Decimal("-100.0000")

    # P2-6: Partial OHLC bar (high present, low=None) clips fail-closed to close-only.
    a_partial = _alert(
        alert_id="partial-ohlc",
        symbol="PRTL",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    partial_bar = ForwardPriceSnapshot(
        symbol="PRTL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        high=Decimal("104.00"),
        low=None,
        price=Decimal("100.20"),
    )
    m_partial = build_post_alert_performance_manifest(
        alerts=[a_partial],
        forward_snapshots=[partial_bar],
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_p = m_partial["records"][0]
    assert rec_p["straddling_bars_clipped_count"] == 1
    assert Decimal(rec_p["mfe_bps"]) == Decimal("20.0000")
    assert rec_p["highest_lossless_tier_reached"] == "T1_BE_10BP"


def test_reaudit_p1_2_cloud_side_never_leaks_from_unrelated_symbol_config(
    tmp_path: Path,
) -> None:
    """Re-audit P1-2: event with unknown tv_alert_id never borrows side from another symbol cfg."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    (pack_dir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps(
            {
                "alerts": [
                    {
                        "alert_id": 202,
                        "symbol": "NASDAQ:AAPL",
                        "condition_type": "moving_up_percents",
                    }
                ],
                "recent_alert_log_events": [
                    {
                        "tv_alert_id": 999,
                        "fire_id": 7,
                        "symbol": "NASDAQ:AAPL",
                        "price": 100.0,
                        "fired_at": "2026-12-16T14:30:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:00+00:00",
                "entries": [
                    {
                        "symbol": "AAPL",
                        "last_price": 97.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert manifest["usable_denominator"] == 0
    assert manifest["missing_horizon_count"] == 1
    assert manifest["denominator_audit"]["missing_side_count"] == 1
    rec = manifest["records"][0]
    assert rec["side"] is None
    assert rec["classification"] == "PENDING_OUTCOME"
    assert rec["pending_reason"] == "MISSING_ALERT_SIDE"


def test_reaudit_p1_3_exact_dedup_merges_track_and_chase_and_flags_conflicts(
    tmp_path: Path,
) -> None:
    """Re-audit P1-3: duplicate merging preserves explicit track & chase evidence, flags diffs."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    # 1) Staged preset lacks opportunity_track; grand-rank copy has TRACK_1_* -> MUST merge!
    # 2) Staged preset lacks peak_confirmed; archive has peak_confirmed=True -> MUST merge!
    # 3) Staged preset has peak_confirmed=False; archive has peak_confirmed=True -> conflict flag!
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "dup-track",
                        "symbol": "F",
                        "side": "BUY",
                        "trigger_price": 12.0,
                        "stop_price": 11.8,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                    {
                        "alert_id": "dup-chase",
                        "symbol": "NVDA",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                    {
                        "alert_id": "dup-conflict",
                        "symbol": "MSFT",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                        "peak_confirmed": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    pl.DataFrame(
        [
            {
                "alert_id": "dup-chase",
                "symbol": "NVDA",
                "side": "BUY",
                "trigger_price": 100.0,
                "stop_price": 99.0,
                "staged_at_utc": "2026-12-16T14:30:00+00:00",
                "peak_confirmed": True,
            },
            {
                "alert_id": "dup-conflict",
                "symbol": "MSFT",
                "side": "BUY",
                "trigger_price": 100.0,
                "stop_price": 99.0,
                "staged_at_utc": "2026-12-16T14:30:00+00:00",
                "peak_confirmed": True,
            },
        ]
    ).write_parquet(pack_dir / "tv_staged_presets.parquet")

    (pack_dir / "tv_grand_rank_alerts.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T14:30:00+00:00",
                "alerts": [
                    {
                        "symbol": "F",
                        "side": "BUY",
                        "opportunity_track": "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
                        "payload": {
                            "alert_id": "dup-track",
                            "symbol": "F",
                            "side": "BUY",
                            "trigger_price": 12.0,
                            "stop_price": 11.8,
                            "staged_at_utc": "2026-12-16T14:30:00+00:00",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:00+00:00",
                "entries": [
                    {"symbol": "F", "last_price": 12.5, "bar_close_utc": "2026-12-16T15:00:00Z"},
                    {
                        "symbol": "NVDA",
                        "last_price": 102.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                    {
                        "symbol": "MSFT",
                        "last_price": 102.0,
                        "bar_close_utc": "2026-12-16T15:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in manifest["records"]}
    assert by_id["dup-track"]["track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert by_id["dup-track"]["opportunity_track"] == "TRACK_1_TECHNICAL_SECTOR_MID_LARGE"
    assert by_id["dup-chase"]["peak_confirmed"] is True
    assert by_id["dup-chase"]["classification"] == "EXTENDED_ENTRY_WINNER"
    assert by_id["dup-conflict"]["peak_confirmed"] is False
    assert "peak_confirmed:False!=True" in by_id["dup-conflict"]["metadata_conflicts"]
    assert manifest["ingestion_audit"]["exact_duplicates_deduplicated_count"] == 3
    assert manifest["ingestion_audit"]["duplicate_metadata_conflicts_count"] == 1
    assert manifest["ingestion_audit"]["ingestion_identity_holds"] is True
    assert manifest["ingestion_degraded"] is True
    assert "DUPLICATE_METADATA_CONFLICTS:1" in manifest["degraded_reasons"]


def test_reaudit_p1_4_exact_2r_division_free_trigger_and_path_independent_t1_floor() -> None:
    """Re-audit P1-4 & P2-1: exact 2R at entry=3.00 hits T3; T1 floor upgrades after T2."""
    long_3 = _alert(
        alert_id="long-3-exact-2r",
        symbol="L3",
        side="LONG",
        entry_price=Decimal("3.00"),
        stop_price=Decimal("2.95"),
    )
    short_3 = _alert(
        alert_id="short-3-exact-2r",
        symbol="S3",
        side="SHORT",
        entry_price=Decimal("3.00"),
        stop_price=Decimal("3.05"),
    )
    tight_path = _alert(
        alert_id="tight-path-t1",
        symbol="TP1",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.92"),
    )
    snaps = [
        # Exact +2.0R (3.10 - 3.00 = 0.10 = 2 * 0.05) -> MUST arm T3 lock at 3.0675 (+225 bps)
        _snap(symbol="L3", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("3.10")),
        _snap(
            symbol="L3",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
            open=Decimal("3.09"),
            high=Decimal("3.09"),
            low=Decimal("3.00"),
            price=Decimal("3.01"),
        ),
        # SHORT mirror: exact +2.0R at 2.90 -> MUST arm T3 lock at 2.9325 (+225 bps)
        _snap(symbol="S3", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("2.90")),
        _snap(
            symbol="S3",
            eval_ts_utc=BASE_TS + timedelta(minutes=2),
            bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
            open=Decimal("2.91"),
            high=Decimal("3.00"),
            low=Decimal("2.91"),
            price=Decimal("2.99"),
        ),
        # P2-1: bar 1 arms T2 at 100.036 (< +10bp); bar 2 clears +10bp -> floor raises to 100.10!
        _snap(symbol="TP1", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.08")),
        _snap(symbol="TP1", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("100.15")),
        _snap(
            symbol="TP1",
            eval_ts_utc=BASE_TS + timedelta(minutes=3),
            bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
            open=Decimal("100.14"),
            high=Decimal("100.14"),
            low=Decimal("100.05"),
            price=Decimal("100.06"),
        ),
    ]

    m_zero = build_post_alert_performance_manifest(
        alerts=[long_3, short_3],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in m_zero["records"]}
    for aid in ("long-3-exact-2r", "short-3-exact-2r"):
        rec = by_id[aid]
        assert rec["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
        assert rec["stopped_out"] is True
        assert Decimal(rec["gross_bps"]) == Decimal("225.0000")
        assert Decimal(rec["gross_r_multiple"]) == Decimal("1.3500")

    m_tp = build_post_alert_performance_manifest(
        alerts=[tight_path],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    tp = m_tp["records"][0]
    assert tp["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"
    assert tp["stopped_out"] is True
    assert Decimal(tp["gross_bps"]) == Decimal("10.0000")
    assert Decimal(tp["net_bps"]) == Decimal("2.0000")


def test_reaudit_p2_hardening_stale_ctx_whitespace_id_strict_bool_and_drift(
    tmp_path: Path,
) -> None:
    """Re-audit P2-3/5/7/8: stale context, whitespace alert_id, strict bool, schema drift."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "   ",
                        "symbol": "STAL",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                        "peak_confirmed": "false",
                        "confirm_delay_sec": 95.0,
                        "daily_change_pct": "85%",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    # Prior-day mover observation (> 4h before alert) -> OMITTED_STALE_CONTEXT
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:00+00:00",
                "entries": [
                    {
                        "symbol": "STAL",
                        "last_price": 95.0,
                        "stage": "PARABOLIC_CLIMAX_SURGE",
                        "bar_close_utc": "2026-12-15T20:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Non-list container in cloud alerts -> surfaces CLOUD_SCHEMA_DRIFT
    (pack_dir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps({"alerts": {}, "recent_alert_log_events": "corrupted"}),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert manifest["total_alerts_ingested"] == 1
    rec = manifest["records"][0]
    assert rec["alert_id"] == "staged_STAL_0"
    assert rec["peak_confirmed"] is False
    assert rec["confirm_delay_sec"] == 95
    assert rec["extended_chase_entry"] is True
    assert rec["stage"] is None
    assert rec["mover_context_status"] == "OMITTED_STALE_CONTEXT"
    assert manifest["ingestion_degraded"] is True
    assert any("MALFORMED_METADATA_FIELDS" in r for r in manifest["degraded_reasons"])
    assert any("CLOUD_SCHEMA_DRIFT" in r for r in manifest["degraded_reasons"])


def test_reaudit2_p1_1_overlap_hit_open_stop_restores_exact_mfe_and_tier() -> None:
    """Re-audit #2 P1-1: overlap hit_open_stop preserves pre-bar MFE and tier (LONG & SHORT)."""
    # 1) LONG MFE preservation repro: +1m quote 100.08 (8bp MFE), +4m quote 100.50 (T1),
    #    +3m..+5m bar hits original stop 99 -> MFE stays 8bp (FALSE_ALARM_NOISE, not chase trap).
    a_long = _alert(
        alert_id="ovl-mfe-long",
        symbol="OVL1",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    snaps_long = [
        _snap(symbol="OVL1", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.08")),
        _snap(symbol="OVL1", eval_ts_utc=BASE_TS + timedelta(minutes=4), price=Decimal("100.50")),
        ForwardPriceSnapshot(
            symbol="OVL1",
            bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            open=Decimal("100.10"),
            high=Decimal("100.50"),
            low=Decimal("98.90"),
            price=Decimal("99.20"),
        ),
    ]
    m_with = build_post_alert_performance_manifest(
        alerts=[a_long],
        forward_snapshots=snaps_long,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_without = build_post_alert_performance_manifest(
        alerts=[a_long],
        forward_snapshots=[snaps_long[0], snaps_long[2]],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_l = m_with["records"][0]
    rec_l_wo = m_without["records"][0]
    assert rec_l["stopped_out"] is True
    assert Decimal(rec_l["mfe_bps"]) == Decimal("8.0000")
    assert rec_l["classification"] == "FALSE_ALARM_NOISE"
    assert rec_l["classification"] == rec_l_wo["classification"]
    assert rec_l["mfe_bps"] == rec_l_wo["mfe_bps"]

    # 2) Mirror SHORT hit_open_stop repro: +1m quote 99.92 (8bp MFE), +4m quote 99.50 (T1),
    #    +3m..+5m bar hits stop 101 -> MFE stays 8bp (FALSE_ALARM_NOISE).
    a_short = _alert(
        alert_id="ovl-mfe-short",
        symbol="OVL2",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    snaps_short = [
        _snap(symbol="OVL2", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("99.92")),
        _snap(symbol="OVL2", eval_ts_utc=BASE_TS + timedelta(minutes=4), price=Decimal("99.50")),
        ForwardPriceSnapshot(
            symbol="OVL2",
            bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            open=Decimal("99.90"),
            high=Decimal("101.10"),
            low=Decimal("99.50"),
            price=Decimal("100.80"),
        ),
    ]
    m_short = build_post_alert_performance_manifest(
        alerts=[a_short],
        forward_snapshots=snaps_short,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_s = m_short["records"][0]
    assert rec_s["stopped_out"] is True
    assert Decimal(rec_s["mfe_bps"]) == Decimal("8.0000")
    assert rec_s["classification"] == "FALSE_ALARM_NOISE"

    # 3) Tier variant: stop 99.85 (15bp risk); +1m 100.12 arms T1 @ 100.10; +2m 100.15 arms T2
    #    (lock 100.0675 < 100.10 so stop unchanged, tier becomes 2); +4m 100.30 arms T3 @ 100.2025;
    #    +3m..+5m bar hits 100.10 -> must restore T2 & mfe_r == 1.0000, NOT stale T1!
    a_tier = _alert(
        alert_id="ovl-tier-variant",
        symbol="OVL3",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.85"),
        alert_ts_utc=BASE_TS,
    )
    snaps_tier = [
        _snap(symbol="OVL3", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.12")),
        _snap(symbol="OVL3", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("100.15")),
        _snap(symbol="OVL3", eval_ts_utc=BASE_TS + timedelta(minutes=4), price=Decimal("100.30")),
        ForwardPriceSnapshot(
            symbol="OVL3",
            bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
            eval_ts_utc=BASE_TS + timedelta(minutes=5),
            open=Decimal("100.14"),
            high=Decimal("100.30"),
            low=Decimal("100.09"),
            price=Decimal("100.12"),
        ),
    ]
    m_tier = build_post_alert_performance_manifest(
        alerts=[a_tier],
        forward_snapshots=snaps_tier,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_t = m_tier["records"][0]
    assert rec_t["stopped_out"] is True
    assert rec_t["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"
    assert Decimal(rec_t["mfe_r"]) == Decimal("1.0000")
    assert Decimal(rec_t["net_bps"]) == Decimal("2.0000")
    assert rec_t["classification"] == "TRUE_EARLY_META_TREND"


def test_reaudit2_p1_2_grand_rank_post_alert_wrapper_fields_gated_causally(
    tmp_path: Path,
) -> None:
    """Re-audit #2 P1-2: post-alert grand-rank wrapper fields never override causal context."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    # Exact Opus 5.5 P1-2 repro:
    # - Alert staged 14:35, entry 12.00, stop 11.80, inner daily_change_pct=30
    # - Causal 14:34 mover has dollar_vol=80,000,000 (Track 1)
    # - Post-alert 15:05 wrapper has early_momentum_rocket=true & price_tier=SMALLCAP (MUST ignore!)
    # - Forward 15:00 quote 12.30 -> Track 1 (25% limit, extended_chase=True) EXTENDED_ENTRY_WINNER
    (pack_dir / "tv_grand_rank_alerts.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:05:00+00:00",
                "alerts": [
                    {
                        "symbol": "GRW",
                        "side": "BUY",
                        "early_momentum_rocket": True,
                        "price_tier": "SMALLCAP_EARLY_1_TO_10",
                        "dollar_vol": 5000000.0,
                        "list_memberships": ["landscape_extreme_movers"],
                        "payload": {
                            "alert_id": "gr-wrapper-gate",
                            "symbol": "GRW",
                            "side": "BUY",
                            "trigger_price": 12.0,
                            "stop_price": 11.8,
                            "daily_change_pct": 30.0,
                            "staged_at_utc": "2026-12-16T14:35:00+00:00",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:05+00:00",
                "entries": [
                    {
                        "symbol": "GRW",
                        "last_price": 12.0,
                        "dollar_vol": 80000000.0,
                        "bar_close_utc": "2026-12-16T14:34:00+00:00",
                    }
                ],
                "full_market_top_movers": [
                    {
                        "symbol": "GRW",
                        "last_price": 12.30,
                        "bar_close_utc": "2026-12-16T15:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec = manifest["records"][0]
    assert rec["track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert rec["extended_chase_entry"] is True
    assert rec["classification"] == "EXTENDED_ENTRY_WINNER"


def test_reaudit2_p1_3_tri_state_track_booleans_and_native_over_mover_merge(
    tmp_path: Path,
) -> None:
    """Re-audit #2 P1-3 & P2-3: tri-state bool conflicts flag both ways; native beats mover."""
    # 1) Direct API tests for False vs True and True vs False on both boolean fields.
    a_f_vs_t = AlertEventRecord(
        alert_id="flag-ft",
        symbol="F1",
        side="LONG",
        alert_ts_utc=BASE_TS,
        entry_price=Decimal("12.00"),
        stop_price=Decimal("11.80"),
        is_flagship_liquid=False,
        early_momentum_rocket=False,
    )
    a_f_vs_t_dup = AlertEventRecord(
        alert_id="flag-ft",
        symbol="F1",
        side="LONG",
        alert_ts_utc=BASE_TS,
        entry_price=Decimal("12.00"),
        stop_price=Decimal("11.80"),
        is_flagship_liquid=True,
        early_momentum_rocket=True,
    )
    a_t_vs_f = AlertEventRecord(
        alert_id="flag-tf",
        symbol="F2",
        side="LONG",
        alert_ts_utc=BASE_TS,
        entry_price=Decimal("12.00"),
        stop_price=Decimal("11.80"),
        is_flagship_liquid=True,
        early_momentum_rocket=True,
    )
    a_t_vs_f_dup = AlertEventRecord(
        alert_id="flag-tf",
        symbol="F2",
        side="LONG",
        alert_ts_utc=BASE_TS,
        entry_price=Decimal("12.00"),
        stop_price=Decimal("11.80"),
        is_flagship_liquid=False,
        early_momentum_rocket=False,
    )
    snaps = [
        _snap(symbol="F1", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("12.50")),
        _snap(symbol="F2", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("12.50")),
    ]
    m_bool = build_post_alert_performance_manifest(
        alerts=[a_f_vs_t, a_f_vs_t_dup, a_t_vs_f, a_t_vs_f_dup],
        forward_snapshots=snaps,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in m_bool["records"]}
    assert by_id["flag-ft"]["track"] == TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert "is_flagship_liquid:False!=True" in by_id["flag-ft"]["metadata_conflicts"]
    assert "early_momentum_rocket:False!=True" in by_id["flag-ft"]["metadata_conflicts"]
    assert by_id["flag-tf"]["track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert "is_flagship_liquid:True!=False" in by_id["flag-tf"]["metadata_conflicts"]
    assert "early_momentum_rocket:True!=False" in by_id["flag-tf"]["metadata_conflicts"]
    assert m_bool["ingestion_audit"]["duplicate_metadata_conflicts_count"] == 4
    assert m_bool["ingestion_degraded"] is True

    # 2) P2-3: Staged alert inherits older mover stage=EARLY_STAGE_IGNITION, while grand-rank
    #    duplicate carries alert-native stage=PARABOLIC_CLIMAX_SURGE -> alert-native MUST win!
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "native-wins",
                        "symbol": "NTW",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (pack_dir / "tv_grand_rank_alerts.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T14:30:00+00:00",
                "alerts": [
                    {
                        "symbol": "NTW",
                        "side": "BUY",
                        "payload": {
                            "alert_id": "native-wins",
                            "symbol": "NTW",
                            "side": "BUY",
                            "trigger_price": 100.0,
                            "stop_price": 99.0,
                            "stage": "PARABOLIC_CLIMAX_SURGE",
                            "staged_at_utc": "2026-12-16T14:30:00+00:00",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T15:00:00+00:00",
                "entries": [
                    {
                        "symbol": "NTW",
                        "last_price": 99.5,
                        "stage": "EARLY_STAGE_IGNITION",
                        "bar_close_utc": "2026-12-16T12:30:00+00:00",
                    }
                ],
                "full_market_top_movers": [
                    {
                        "symbol": "NTW",
                        "last_price": 102.0,
                        "bar_close_utc": "2026-12-16T15:00:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_native = run_monitor_from_manifest_dir(
        manifest_dir=manifest_dir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_n = m_native["records"][0]
    assert rec_n["stage"] == "PARABOLIC_CLIMAX_SURGE"
    assert rec_n["extended_chase_entry"] is True
    assert rec_n["classification"] == "EXTENDED_ENTRY_WINNER"
    assert rec_n["metadata_conflicts"] == []


def test_reaudit2_p2_hold_baseline_bounds_and_forward_container_drift(tmp_path: Path) -> None:
    """Re-audit #2 P2-1 & P2-2: insufficient portfolio sample holds track bounds; drift flagged."""
    # Two Track 1 chase traps (< min_optuna_sample_size=3): must hold baseline 87/83 & [45, 110].
    a1 = _alert(
        alert_id="c1",
        symbol="C1",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        peak_confirmed=True,
    )
    a2 = _alert(
        alert_id="c2",
        symbol="C2",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        peak_confirmed=True,
    )
    snaps = [
        _snap(symbol="C1", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("98.50")),
        _snap(symbol="C2", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("98.50")),
    ]
    manifest = build_post_alert_performance_manifest(
        alerts=[a1, a2],
        forward_snapshots=snaps,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    sig = manifest["compounding_tuning_signals"]
    assert sig["optuna_ready"] is False
    adj = sig["recommended_confirm_window_adjustment"]
    assert adj["direction"] == "HOLD_INSUFFICIENT_SAMPLE"
    assert adj["delta_sec"] == 0
    assert adj["recommended_track1_confirm_sec"] == 87
    assert adj["recommended_track2_confirm_sec"] == 83
    assert sig["optuna_param_bounds"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE][
        "early_to_after_confirm_window_sec"
    ] == [45, 110]

    # Forward snapshots container drift: unrecognized key AND non-list value both flag drift.
    empty_dir = tmp_path / "empty_manifests"
    empty_dir.mkdir()
    bad_key_file = tmp_path / "bad_key.json"
    bad_key_file.write_text(json.dumps({"data": []}), encoding="utf-8")
    m_key = run_monitor_from_manifest_dir(
        manifest_dir=empty_dir,
        forward_snapshots_path=bad_key_file,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_key["ingestion_degraded"] is True
    assert (
        "FORWARD_SNAPSHOTS_SCHEMA_DRIFT:MISSING_SNAPSHOTS_CONTAINER_KEY"
        in (m_key["degraded_reasons"])
    )

    bad_type_file = tmp_path / "bad_type.json"
    bad_type_file.write_text(json.dumps({"snapshots": {}}), encoding="utf-8")
    m_type = run_monitor_from_manifest_dir(
        manifest_dir=empty_dir,
        forward_snapshots_path=bad_type_file,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_type["ingestion_degraded"] is True
    assert (
        "FORWARD_SNAPSHOTS_SCHEMA_DRIFT:SNAPSHOTS_CONTAINER_NOT_LIST"
        in (m_type["degraded_reasons"])
    )


def test_reaudit3_p1_1_overlap_state_restore_without_stop_change_long_short_and_tier() -> None:
    """Re-audit #3 P1-1: overlap restore triggers on ANY mid-bar state change, not only stops."""
    # Repro A (LONG): +4m quote 100.08 (no stop change) inside +3m..+5m bar hitting stop 99.
    a_long = _alert(
        alert_id="repro-a-long",
        symbol="RAL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    bar_long = ForwardPriceSnapshot(
        symbol="RAL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.10"),
        high=Decimal("100.50"),
        low=Decimal("98.90"),
        price=Decimal("99.20"),
    )
    for mid_snaps in (
        [],
        [_snap(symbol="RAL", eval_ts_utc=BASE_TS + timedelta(minutes=4), price=Decimal("100.50"))],
        [_snap(symbol="RAL", eval_ts_utc=BASE_TS + timedelta(minutes=4), price=Decimal("100.08"))],
    ):
        m = build_post_alert_performance_manifest(
            alerts=[a_long],
            forward_snapshots=[*mid_snaps, bar_long],
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rec = m["records"][0]
        assert rec["stopped_out"] is True
        assert Decimal(rec["mfe_bps"]) == Decimal("0.0000")
        assert rec["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    # Repro A (SHORT): +4m quote 99.92 (no stop change) inside +3m..+5m bar hitting stop 101.
    a_short = _alert(
        alert_id="repro-a-short",
        symbol="RAS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    bar_short = ForwardPriceSnapshot(
        symbol="RAS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("99.90"),
        high=Decimal("101.10"),
        low=Decimal("99.50"),
        price=Decimal("100.80"),
    )
    m_short = build_post_alert_performance_manifest(
        alerts=[a_short],
        forward_snapshots=[
            _snap(
                symbol="RAS",
                eval_ts_utc=BASE_TS + timedelta(minutes=4),
                price=Decimal("99.92"),
            ),
            bar_short,
        ],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_s = m_short["records"][0]
    assert rec_s["stopped_out"] is True
    assert Decimal(rec_s["mfe_bps"]) == Decimal("0.0000")
    assert rec_s["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    # Repro B (Tier variant): +1m 100.12 arms T1 @ 100.10 (0.8R); +2m 100.15 hits T2 with
    # unchanged stop 100.10; bar +1.5m..+5m hits 100.10 -> restores T1 & mfe_r=0.8000 (NOISE).
    a_tier = _alert(
        alert_id="repro-b-tier",
        symbol="RBT",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.85"),
        alert_ts_utc=BASE_TS,
    )
    m_tier = build_post_alert_performance_manifest(
        alerts=[a_tier],
        forward_snapshots=[
            _snap(
                symbol="RBT", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.12")
            ),
            _snap(
                symbol="RBT", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("100.15")
            ),
            ForwardPriceSnapshot(
                symbol="RBT",
                bar_open_ts_utc=BASE_TS + timedelta(seconds=90),
                eval_ts_utc=BASE_TS + timedelta(minutes=5),
                open=Decimal("100.14"),
                high=Decimal("100.30"),
                low=Decimal("100.09"),
                price=Decimal("100.12"),
            ),
        ],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_t = m_tier["records"][0]
    assert rec_t["stopped_out"] is True
    assert rec_t["highest_lossless_tier_reached"] == "T1_BE_10BP"
    assert Decimal(rec_t["mfe_r"]) == Decimal("0.8000")
    assert rec_t["classification"] == "FALSE_ALARM_NOISE"


@pytest.mark.parametrize(
    ("field", "wrapper_value", "expected_record_key", "causal_expected"),
    [
        ("peak_confirmed", True, "peak_confirmed", True),
        ("stage", "PARABOLIC_CLIMAX_SURGE", "stage", "PARABOLIC_CLIMAX_SURGE"),
        ("early_ignition_detected", True, "early_ignition_detected", True),
        ("daily_change_pct", 55.0, "daily_change_pct", "55.0000"),
        ("confirm_delay_sec", 95, "confirm_delay_sec", 95),
        ("liquidity_tier", "SMALLCAP_EARLY_1_TO_10", "track", TRACK_2_SMALL_CAP_EARLY_EXTREME),
        ("price_tier", "SMALLCAP_EARLY_1_TO_10", "track", TRACK_2_SMALL_CAP_EARLY_EXTREME),
        ("is_flagship_liquid", True, "track", TRACK_1_TECHNICAL_SECTOR_MID_LARGE),
        ("dollar_vol", 80000000.0, "track", TRACK_1_TECHNICAL_SECTOR_MID_LARGE),
        ("early_momentum_rocket", True, "track", TRACK_2_SMALL_CAP_EARLY_EXTREME),
        (
            "list_memberships",
            ["lossless_high_liq_mid_large_caps"],
            "track",
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        ),
    ],
)
def test_reaudit3_p2_all_11_grand_rank_wrapper_gates_parametrized(
    tmp_path: Path,
    field: str,
    wrapper_value: Any,
    expected_record_key: str,
    causal_expected: Any,
) -> None:
    """Re-audit #3 P2-5: all 11 grand-rank wrapper fields reject post-alert and accept causal."""
    entry_px = 12.0 if causal_expected == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else 50.0
    stop_px = entry_px - 0.5
    base_alert: dict[str, Any] = {
        "symbol": "GAT",
        "side": "BUY",
        field: wrapper_value,
        "payload": {
            "alert_id": f"gate-{field}",
            "symbol": "GAT",
            "side": "BUY",
            "trigger_price": entry_px,
            "stop_price": stop_px,
            "staged_at_utc": "2026-12-16T14:35:00+00:00",
        },
    }
    if field == "early_momentum_rocket":
        # Low price (< 15) + high causal dollar_vol (80M) so ONLY rocket flips to Track 2.
        base_alert["payload"]["trigger_price"] = 12.0
        base_alert["payload"]["stop_price"] = 11.8

    for label, gen_ts, should_apply in (
        ("post_alert", "2026-12-16T15:05:00+00:00", False),
        ("causal", "2026-12-16T14:35:00+00:00", True),
    ):
        mdir = tmp_path / f"{field}_{label}"
        pdir = mdir / "tv_sota_pack"
        pdir.mkdir(parents=True)
        (pdir / "tv_grand_rank_alerts.json").write_text(
            json.dumps({"generated_at_utc": gen_ts, "alerts": [base_alert]}),
            encoding="utf-8",
        )
        if field in {"early_momentum_rocket", "liquidity_tier", "price_tier"}:
            mover_px = 12.0 if field == "early_momentum_rocket" else entry_px
            (mdir / "live_whole_market_movers_manifest.json").write_text(
                json.dumps(
                    {
                        "generated_at_utc": "2026-12-16T14:35:00+00:00",
                        "entries": [
                            {
                                "symbol": "GAT",
                                "last_price": mover_px,
                                "dollar_vol": 80000000.0,
                                "bar_close_utc": "2026-12-16T14:34:00+00:00",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
        manifest = run_monitor_from_manifest_dir(
            manifest_dir=mdir,
            generated_at_utc=FIXED_GENERATED_AT,
        )
        val = manifest["records"][0][expected_record_key]
        if should_apply:
            assert val == causal_expected
        else:
            assert val != causal_expected


def test_reaudit3_p2_bounds_geometry_cloud_tokens_and_oversized_interval(
    tmp_path: Path,
) -> None:
    """Re-audit #3 P2-2/3/4/6: hold empty track bounds, reject bad bar geom, whole-token cloud."""
    # P2-2 + W49C: 3 usable Track 1 alerts fail closed (< 30), and 30 Track 1 alerts across 20
    # NYSE sessions with valid Track 1 PBO are optuna_ready while empty Track 2 keeps [35, 95].
    t1_small_alerts = [
        _alert(
            alert_id=f"t1-sm-{i}",
            symbol=f"SM{i}",
            entry_price=Decimal("100"),
            stop_price=Decimal("99"),
            dollar_vol=Decimal("50000000"),
        )
        for i in range(3)
    ]
    t1_small_snaps = [
        _snap(symbol=f"SM{i}", eval_ts_utc=BASE_TS + timedelta(minutes=5), price=Decimal("102"))
        for i in range(3)
    ]
    m_small = build_post_alert_performance_manifest(
        alerts=t1_small_alerts,
        forward_snapshots=t1_small_snaps,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_small["compounding_tuning_signals"]["optuna_ready"] is False

    t1_alerts = [
        _alert(
            alert_id=f"t1-{i}",
            symbol=f"S{i}",
            alert_ts_utc=_fit_session_ts(i, session_count=20),
            entry_price=Decimal("100"),
            stop_price=Decimal("99"),
            dollar_vol=Decimal("50000000"),
        )
        for i in range(30)
    ]
    t1_snaps = [
        _snap(
            symbol=f"S{i}",
            eval_ts_utc=_fit_session_ts(i, session_count=20) + timedelta(minutes=5),
            price=Decimal("102"),
        )
        for i in range(30)
    ]
    m_b = build_post_alert_performance_manifest(
        alerts=t1_alerts,
        forward_snapshots=t1_snaps,
        cpcv_pbo_by_track={TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 0.25},
        grading_mode="FIT_PREWALL",
        generated_at_utc=FIT_GENERATED_AT,
    )
    assert m_b["compounding_tuning_signals"]["optuna_ready"] is True
    assert m_b["compounding_tuning_signals"]["optuna_param_bounds"][
        TRACK_2_SMALL_CAP_EARLY_EXTREME
    ]["early_to_after_confirm_window_sec"] == [35, 95]

    # P2-3: zero-duration OHLC range and contradictory open/interval fail closed.
    with pytest.raises(CausalGuardViolationError, match="zero-duration"):
        ForwardPriceSnapshot(
            symbol="GEO",
            bar_open_ts_utc=BASE_TS,
            eval_ts_utc=BASE_TS,
            high=Decimal("101"),
            low=Decimal("99"),
            price=Decimal("100"),
        )
    with pytest.raises(CausalGuardViolationError, match="disagree"):
        ForwardPriceSnapshot(
            symbol="GEO",
            bar_open_ts_utc=BASE_TS + timedelta(seconds=59),
            eval_ts_utc=BASE_TS + timedelta(seconds=60),
            bar_interval_sec=300,
            high=Decimal("101"),
            low=Decimal("99"),
            price=Decimal("100"),
        )

    # P2-6: oversized bar_interval_sec in forward file is quarantined (no OverflowError crash).
    empty_dir = tmp_path / "empty_ovf"
    empty_dir.mkdir()
    ovf_file = tmp_path / "oversized.json"
    ovf_file.write_text(
        json.dumps(
            [
                {
                    "symbol": "OVF",
                    "eval_ts_utc": "2026-12-16T14:35:00+00:00",
                    "bar_interval_sec": 300_000_000_000,
                    "price": 100.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    m_ovf = run_monitor_from_manifest_dir(
        manifest_dir=empty_dir,
        forward_snapshots_path=ovf_file,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_ovf["source_provenance"]["forward_snapshots_file"]["skipped_malformed_rows"] == 1
    assert m_ovf["ingestion_degraded"] is True

    # P2-4: whole-token matching avoids guessing LONG on "support_break" / "supertrend".
    cdir = tmp_path / "cloud_tokens"
    cpdir = cdir / "tv_sota_pack"
    cpdir.mkdir(parents=True)
    (cpdir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps(
            {
                "alerts": [
                    {"alert_id": 1, "condition_type": "support_break"},
                    {"alert_id": 2, "condition_type": "supertrend"},
                ],
                "recent_alert_log_events": [
                    {
                        "tv_alert_id": 1,
                        "fire_id": 10,
                        "symbol": "NASDAQ:SUP",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "price": 100.0,
                    },
                    {
                        "tv_alert_id": 2,
                        "fire_id": 20,
                        "symbol": "NASDAQ:STR",
                        "fired_at": "2026-12-16T14:30:00Z",
                        "price": 100.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    m_tok = run_monitor_from_manifest_dir(
        manifest_dir=cdir,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert all(r["side"] is None for r in m_tok["records"])
    assert all(r["pending_reason"] == "MISSING_ALERT_SIDE" for r in m_tok["records"])


def test_reaudit4_p1_aggregate_bar_preserves_finer_bar_lock_long_and_short() -> None:
    """Re-audit #4 P1: aggregate bar never erases a lock proven by contiguous finer OHLC bars."""
    # 1) Exact Opus 5.5 LONG repro: A [T,T+1m] + B [T+1m,T+2m] arm T3 @ 101.35; N [T+2m,T+3m]
    #    drops to 98.5. Adding aggregate W [T,T+3m] (or omitting N) MUST keep T3 exit @ 101.35.
    a_long = _alert(
        alert_id="agg-long",
        symbol="AGGL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    bar_a_l = ForwardPriceSnapshot(
        symbol="AGGL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("102.20"),
        low=Decimal("99.90"),
        price=Decimal("102.10"),
    )
    bar_b_l = ForwardPriceSnapshot(
        symbol="AGGL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("102.10"),
        high=Decimal("102.30"),
        low=Decimal("101.80"),
        price=Decimal("102.00"),
    )
    bar_n_l = ForwardPriceSnapshot(
        symbol="AGGL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.00"),
        high=Decimal("102.00"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    bar_w_l = ForwardPriceSnapshot(
        symbol="AGGL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.00"),
        high=Decimal("102.30"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    for snaps_l in (
        [bar_a_l, bar_b_l, bar_n_l],
        [bar_a_l, bar_b_l, bar_n_l, bar_w_l],
        [bar_a_l, bar_b_l, bar_w_l],
    ):
        m_l = build_post_alert_performance_manifest(
            alerts=[a_long],
            forward_snapshots=snaps_l,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rec = m_l["records"][0]
        assert rec["stopped_out"] is True
        assert Decimal(rec["realized_exit_price"]) == Decimal("101.350000")
        assert rec["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
        assert Decimal(rec["mfe_bps"]) == Decimal("230.0000")
        assert Decimal(rec["net_bps"]) == Decimal("127.0000")
        assert rec["classification"] == "TRUE_EARLY_META_TREND"

    # 2) Mirror SHORT repro: A [T,T+1m] + B [T+1m,T+2m] arm T3 @ 98.65; N [T+2m,T+3m] spikes
    #    to 101.5. Adding W [T,T+3m] (or omitting N) MUST keep T3 exit @ 98.65.
    a_short = _alert(
        alert_id="agg-short",
        symbol="AGGS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    bar_a_s = ForwardPriceSnapshot(
        symbol="AGGS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("97.80"),
        price=Decimal("97.90"),
    )
    bar_b_s = ForwardPriceSnapshot(
        symbol="AGGS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("97.90"),
        high=Decimal("98.20"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    bar_n_s = ForwardPriceSnapshot(
        symbol="AGGS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("98.00"),
        high=Decimal("101.50"),
        low=Decimal("98.00"),
        price=Decimal("101.40"),
    )
    bar_w_s = ForwardPriceSnapshot(
        symbol="AGGS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.00"),
        high=Decimal("101.50"),
        low=Decimal("97.70"),
        price=Decimal("101.40"),
    )
    for snaps_s in (
        [bar_a_s, bar_b_s, bar_n_s],
        [bar_a_s, bar_b_s, bar_n_s, bar_w_s],
        [bar_a_s, bar_b_s, bar_w_s],
    ):
        m_s = build_post_alert_performance_manifest(
            alerts=[a_short],
            forward_snapshots=snaps_s,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rec = m_s["records"][0]
        assert rec["stopped_out"] is True
        assert Decimal(rec["realized_exit_price"]) == Decimal("98.650000")
        assert rec["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
        assert Decimal(rec["mfe_bps"]) == Decimal("230.0000")
        assert Decimal(rec["net_bps"]) == Decimal("127.0000")
        assert rec["classification"] == "TRUE_EARLY_META_TREND"

    # 3) Non-stopping partitioned aggregate: A has old low 99.9, B+N stay above 101.35.
    #    Aggregate W [T,T+3m] with low 99.9 (from A) defers to N and NEVER falsely stops out.
    bar_n_hold = ForwardPriceSnapshot(
        symbol="AGGL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.00"),
        high=Decimal("102.10"),
        low=Decimal("101.50"),
        price=Decimal("101.60"),
    )
    bar_w_hold = ForwardPriceSnapshot(
        symbol="AGGL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.00"),
        high=Decimal("102.30"),
        low=Decimal("99.90"),
        price=Decimal("101.60"),
    )
    m_hold = build_post_alert_performance_manifest(
        alerts=[a_long],
        forward_snapshots=[bar_a_l, bar_b_l, bar_n_hold, bar_w_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_h = m_hold["records"][0]
    assert rec_h["stopped_out"] is False
    assert Decimal(rec_h["net_bps"]) == Decimal("152.0000")
    assert rec_h["classification"] == "TRUE_EARLY_META_TREND"

    # 4) Shared-close surviving wider bar + narrower sibling without earlier finer bars:
    #    W [T,T+5m] arms T2 @ 100.45 at T+5m; N [T+4m,T+5m] with low 100.2 MUST NOT use W's
    #    same-close coverage to falsely stop out on N's low.
    a_sib = _alert(
        alert_id="shared-surv",
        symbol="SHRS",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    w_surv = ForwardPriceSnapshot(
        symbol="SHRS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("101.50"),
        low=Decimal("99.50"),
        price=Decimal("101.20"),
    )
    n_surv = ForwardPriceSnapshot(
        symbol="SHRS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.30"),
        high=Decimal("101.50"),
        low=Decimal("100.20"),
        price=Decimal("101.20"),
    )
    m_sib = build_post_alert_performance_manifest(
        alerts=[a_sib],
        forward_snapshots=[w_surv, n_surv],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_sib = m_sib["records"][0]
    assert rec_sib["stopped_out"] is False
    assert rec_sib["highest_lossless_tier_reached"] == "T2_1R_LOCK_045R"
    assert Decimal(rec_sib["net_bps"]) == Decimal("112.0000")
    assert rec_sib["classification"] == "TRUE_EARLY_META_TREND"


def test_reaudit4_p2_extreme_timestamps_and_active_session_gate(tmp_path: Path) -> None:
    """Re-audit #4 P2-1/P2-3: extreme timestamps never crash; active_session is causally gated."""
    # 1) Alert at datetime.max-1s: never raises OverflowError when checking max_horizon_sec.
    far_future = _alert(
        alert_id="max-ts-alert",
        symbol="MAXT",
        alert_ts_utc=datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
    )
    m_max = build_post_alert_performance_manifest(
        alerts=[far_future],
        forward_snapshots=[
            _snap(
                symbol="MAXT",
                eval_ts_utc=BASE_TS + timedelta(minutes=5),
                price=Decimal("101.00"),
            )
        ],
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_max["causal_rejected_alerts_count"] == 1
    assert m_max["records"][0]["pending_reason"] == "FUTURE_ALERT_TIMESTAMP_AFTER_GENERATED_AT"

    # 2) UTC conversion underflow at year 0001+05:00 -> CausalGuardViolationError (quarantined).
    empty_dir = tmp_path / "empty_ts"
    empty_dir.mkdir()
    bad_ts_file = tmp_path / "bad_utc_overflow.json"
    bad_ts_file.write_text(
        json.dumps([{"symbol": "MINU", "eval_ts_utc": "0001-01-01T00:00:00+05:00", "price": 10.0}]),
        encoding="utf-8",
    )
    m_min = run_monitor_from_manifest_dir(
        manifest_dir=empty_dir,
        forward_snapshots_path=bad_ts_file,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_min["source_provenance"]["forward_snapshots_file"]["skipped_malformed_rows"] == 1
    assert m_min["ingestion_degraded"] is True

    # 3) Grand-rank top-level active_session is gated by outer_is_causal.
    for label, gen_ts, expected_session in (
        ("post_alert", "2026-12-16T16:05:00+00:00", None),
        ("causal", "2026-12-16T14:30:00+00:00", "REGULAR"),
    ):
        mdir = tmp_path / f"sess_{label}"
        pdir = mdir / "tv_sota_pack"
        pdir.mkdir(parents=True)
        (pdir / "tv_grand_rank_alerts.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": gen_ts,
                    "active_session": "REGULAR",
                    "alerts": [
                        {
                            "symbol": "SES",
                            "side": "BUY",
                            "payload": {
                                "alert_id": f"ses-{label}",
                                "symbol": "SES",
                                "side": "BUY",
                                "trigger_price": 100.0,
                                "stop_price": 99.0,
                                "staged_at_utc": "2026-12-16T14:30:00+00:00",
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        m_ses = run_monitor_from_manifest_dir(
            manifest_dir=mdir,
            generated_at_utc=FIXED_GENERATED_AT,
        )
        assert m_ses["records"][0]["session"] == expected_session


def test_reaudit5_p1_1_aggregate_old_low_and_gapped_sibling_long_and_short() -> None:
    """Re-audit #5 P1-1: aggregate bar with covering bars' old extreme never falsely stops out."""
    # 1) LONG & SHORT A, B, W_hold WITHOUT N: W_hold carries A's old extreme (99.9 / 100.1)
    #    and closes safely past T3 lock (101.6 / 98.4) -> MUST NOT stop out!
    a_l = _alert(
        alert_id="hold-no-n-l",
        symbol="HNNL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    a_l_1 = ForwardPriceSnapshot(
        symbol="HNNL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("102.20"),
        low=Decimal("99.90"),
        price=Decimal("102.10"),
    )
    b_l_2 = ForwardPriceSnapshot(
        symbol="HNNL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("102.10"),
        high=Decimal("102.30"),
        low=Decimal("101.80"),
        price=Decimal("102.00"),
    )
    w_l_hold = ForwardPriceSnapshot(
        symbol="HNNL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.00"),
        high=Decimal("102.30"),
        low=Decimal("99.90"),
        price=Decimal("101.60"),
    )
    m_hl = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[a_l_1, b_l_2, w_l_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_hl = m_hl["records"][0]
    assert rec_hl["stopped_out"] is False
    assert rec_hl["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert Decimal(rec_hl["net_bps"]) == Decimal("152.0000")
    assert rec_hl["classification"] == "TRUE_EARLY_META_TREND"

    # Complete finer winning series (A, B, N_hold) == (A, B, N_hold, W_hold)
    n_l_hold = ForwardPriceSnapshot(
        symbol="HNNL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.00"),
        high=Decimal("102.10"),
        low=Decimal("101.50"),
        price=Decimal("101.60"),
    )
    m_hl_finer = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[a_l_1, b_l_2, n_l_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_hl_both = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[a_l_1, b_l_2, n_l_hold, w_l_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    for k in (
        "realized_exit_price",
        "highest_lossless_tier_reached",
        "net_bps",
        "classification",
    ):
        assert m_hl_both["records"][0][k] == m_hl_finer["records"][0][k]

    a_s = _alert(
        alert_id="hold-no-n-s",
        symbol="HNNS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    a_s_1 = ForwardPriceSnapshot(
        symbol="HNNS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("97.80"),
        price=Decimal("97.90"),
    )
    b_s_2 = ForwardPriceSnapshot(
        symbol="HNNS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("97.90"),
        high=Decimal("98.20"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    w_s_hold = ForwardPriceSnapshot(
        symbol="HNNS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("97.70"),
        price=Decimal("98.40"),
    )
    m_hs = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[a_s_1, b_s_2, w_s_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_hs = m_hs["records"][0]
    assert rec_hs["stopped_out"] is False
    assert rec_hs["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert Decimal(rec_hs["net_bps"]) == Decimal("152.0000")
    assert rec_hs["classification"] == "TRUE_EARLY_META_TREND"

    n_s_hold = ForwardPriceSnapshot(
        symbol="HNNS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("98.00"),
        high=Decimal("98.50"),
        low=Decimal("97.90"),
        price=Decimal("98.40"),
    )
    m_hs_finer = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[a_s_1, b_s_2, n_s_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_hs_both = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[a_s_1, b_s_2, n_s_hold, w_s_hold],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    for k in (
        "realized_exit_price",
        "highest_lossless_tier_reached",
        "net_bps",
        "classification",
    ):
        assert m_hs_both["records"][0][k] == m_hs_finer["records"][0][k]

    # 2) Exact Opus 5.5 Repro 2 (LONG & SHORT): W, C vs A, W, C vs A, W, gapped N, C!
    a_r2_l = _alert(
        alert_id="r2-long",
        symbol="R2L",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    r2_a_l = ForwardPriceSnapshot(
        symbol="R2L",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.50"),
        low=Decimal("99.90"),
        price=Decimal("100.40"),
    )
    r2_w_l = ForwardPriceSnapshot(
        symbol="R2L",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("100.90"),
        low=Decimal("99.90"),
        price=Decimal("100.80"),
    )
    r2_ngap_l = ForwardPriceSnapshot(
        symbol="R2L",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.70"),
        high=Decimal("100.90"),
        low=Decimal("100.60"),
        price=Decimal("100.80"),
    )
    r2_c_l = ForwardPriceSnapshot(
        symbol="R2L",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=5),
        eval_ts_utc=BASE_TS + timedelta(minutes=10),
        open=Decimal("100.80"),
        high=Decimal("104.00"),
        low=Decimal("100.70"),
        price=Decimal("103.90"),
    )
    for snaps_r2_l in (
        [r2_w_l, r2_c_l],
        [r2_a_l, r2_w_l, r2_c_l],
        [r2_a_l, r2_w_l, r2_ngap_l, r2_c_l],
    ):
        m = build_post_alert_performance_manifest(
            alerts=[a_r2_l],
            forward_snapshots=snaps_r2_l,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rec = m["records"][0]
        assert rec["stopped_out"] is False
        assert Decimal(rec["realized_exit_price"]) == Decimal("103.9000")
        assert rec["highest_lossless_tier_reached"] == "T4_3R_CLIMAX_REV"
        assert Decimal(rec["net_bps"]) == Decimal("382.0000")
        assert rec["classification"] == "TRUE_EARLY_META_TREND"

    # Mirror SHORT Repro 2: W, C vs A, W, C vs A, W, gapped N, C!
    a_r2_s = _alert(
        alert_id="r2-short",
        symbol="R2S",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    r2_a_s = ForwardPriceSnapshot(
        symbol="R2S",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("99.50"),
        price=Decimal("99.60"),
    )
    r2_w_s = ForwardPriceSnapshot(
        symbol="R2S",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("99.10"),
        price=Decimal("99.20"),
    )
    r2_ngap_s = ForwardPriceSnapshot(
        symbol="R2S",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("99.30"),
        high=Decimal("99.40"),
        low=Decimal("99.10"),
        price=Decimal("99.20"),
    )
    r2_c_s = ForwardPriceSnapshot(
        symbol="R2S",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=5),
        eval_ts_utc=BASE_TS + timedelta(minutes=10),
        open=Decimal("99.20"),
        high=Decimal("99.30"),
        low=Decimal("96.00"),
        price=Decimal("96.10"),
    )
    for snaps_r2_s in (
        [r2_w_s, r2_c_s],
        [r2_a_s, r2_w_s, r2_c_s],
        [r2_a_s, r2_w_s, r2_ngap_s, r2_c_s],
    ):
        m = build_post_alert_performance_manifest(
            alerts=[a_r2_s],
            forward_snapshots=snaps_r2_s,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rec = m["records"][0]
        assert rec["stopped_out"] is False
        assert Decimal(rec["realized_exit_price"]) == Decimal("96.1000")
        assert rec["highest_lossless_tier_reached"] == "T4_3R_CLIMAX_REV"
        assert Decimal(rec["net_bps"]) == Decimal("382.0000")
        assert rec["classification"] == "TRUE_EARLY_META_TREND"


def test_reaudit5_p1_2_straddling_aggregate_never_preempts_finer_sibling_long_and_short() -> None:
    """Re-audit #5 P1-2: clipped straddling aggregate never pre-empts or re-stops finer sibling."""
    # 1) LONG: A, B, N vs A, B, N, W' (W' opens at T-2m, before alert at T, closes 98.60).
    a_l = _alert(
        alert_id="strad-l",
        symbol="STRL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    a_bar_l = ForwardPriceSnapshot(
        symbol="STRL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("102.20"),
        low=Decimal("99.90"),
        price=Decimal("102.10"),
    )
    b_bar_l = ForwardPriceSnapshot(
        symbol="STRL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("102.10"),
        high=Decimal("102.30"),
        low=Decimal("101.80"),
        price=Decimal("102.00"),
    )
    n_bar_l = ForwardPriceSnapshot(
        symbol="STRL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.00"),
        high=Decimal("102.00"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    w_strad_l = ForwardPriceSnapshot(
        symbol="STRL",
        bar_open_ts_utc=BASE_TS - timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("99.50"),
        high=Decimal("102.30"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    m_base_l = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[a_bar_l, b_bar_l, n_bar_l],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_strad_l = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[a_bar_l, b_bar_l, n_bar_l, w_strad_l],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    r_bl = m_base_l["records"][0]
    r_sl = m_strad_l["records"][0]
    assert r_sl["straddling_bars_clipped_count"] == 1
    assert r_sl["stopped_out"] is True
    assert r_sl["realized_exit_price"] == r_bl["realized_exit_price"] == "101.3500"
    assert r_sl["highest_lossless_tier_reached"] == r_bl["highest_lossless_tier_reached"]
    assert r_sl["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert r_sl["net_bps"] == r_bl["net_bps"] == "127.0000"
    assert r_sl["classification"] == r_bl["classification"] == "TRUE_EARLY_META_TREND"

    # 2) Mirror SHORT: A, B, N vs A, B, N, W' (W' opens at T-2m, closes 101.40).
    a_s = _alert(
        alert_id="strad-s",
        symbol="STRS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    a_bar_s = ForwardPriceSnapshot(
        symbol="STRS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("97.80"),
        price=Decimal("97.90"),
    )
    b_bar_s = ForwardPriceSnapshot(
        symbol="STRS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("97.90"),
        high=Decimal("98.20"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    n_bar_s = ForwardPriceSnapshot(
        symbol="STRS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("98.00"),
        high=Decimal("101.50"),
        low=Decimal("98.00"),
        price=Decimal("101.40"),
    )
    w_strad_s = ForwardPriceSnapshot(
        symbol="STRS",
        bar_open_ts_utc=BASE_TS - timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.50"),
        high=Decimal("101.50"),
        low=Decimal("97.70"),
        price=Decimal("101.40"),
    )
    m_base_s = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[a_bar_s, b_bar_s, n_bar_s],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    m_strad_s = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[a_bar_s, b_bar_s, n_bar_s, w_strad_s],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    r_bs = m_base_s["records"][0]
    r_ss = m_strad_s["records"][0]
    assert r_ss["straddling_bars_clipped_count"] == 1
    assert r_ss["stopped_out"] is True
    assert r_ss["realized_exit_price"] == r_bs["realized_exit_price"] == "98.6500"
    assert r_ss["highest_lossless_tier_reached"] == r_bs["highest_lossless_tier_reached"]
    assert r_ss["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert r_ss["net_bps"] == r_bs["net_bps"] == "127.0000"
    assert r_ss["classification"] == r_bs["classification"] == "TRUE_EARLY_META_TREND"

    # 3) Clipped sibling at identical close MUST NOT re-test a T1 lock just armed at the close.
    a_t1 = _alert(
        alert_id="strad-t1-edge",
        symbol="ST1E",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    n_t1 = ForwardPriceSnapshot(
        symbol="ST1E",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("99.90"),
        price=Decimal("100.10"),
    )
    w_t1_strad = ForwardPriceSnapshot(
        symbol="ST1E",
        bar_open_ts_utc=BASE_TS - timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("99.80"),
        high=Decimal("100.10"),
        low=Decimal("99.70"),
        price=Decimal("100.10"),
    )
    n_t2 = ForwardPriceSnapshot(
        symbol="ST1E",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("100.20"),
        high=Decimal("102.00"),
        low=Decimal("100.15"),
        price=Decimal("101.90"),
    )
    m_t1 = build_post_alert_performance_manifest(
        alerts=[a_t1],
        forward_snapshots=[n_t1, w_t1_strad, n_t2],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    r_t1 = m_t1["records"][0]
    assert r_t1["stopped_out"] is False
    assert r_t1["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert Decimal(r_t1["net_bps"]) == Decimal("182.0000")


def test_reaudit5_p2_huge_epoch_huge_decimal_and_outer_opportunity_track_gate(
    tmp_path: Path,
) -> None:
    """Re-audit #5 P2-1/2/3: 400-digit epoch, 1e25 decimal, and outer wrapper track gating."""
    # 1) P2-1 & P2-2: 400-digit JSON epoch integer + 1e25 snapshot price + 1e25 daily_change_pct
    #    are all quarantined cleanly without raising OverflowError or decimal.InvalidOperation.
    mdir = tmp_path / "m_extreme"
    pdir = mdir / "tv_sota_pack"
    pdir.mkdir(parents=True)
    huge_int_json = (
        '{"presets": ['
        '{"alert_id": "huge-ep", "symbol": "HUG", "side": "BUY", '
        '"trigger_price": 100.0, "stop_price": 99.0, "staged_at_utc": ' + ("9" * 400) + "},"
        '{"alert_id": "huge-dec", "symbol": "HUG", "side": "BUY", '
        '"trigger_price": 100.0, "stop_price": 99.0, "daily_change_pct": 1e25, '
        '"staged_at_utc": "2026-12-16T14:30:00+00:00"}'
        "]}"
    )
    (pdir / "staged_tv_presets.json").write_text(huge_int_json, encoding="utf-8")
    snap_file = tmp_path / "snaps_extreme.json"
    snap_file.write_text(
        "["
        '{"symbol": "HUG", "eval_ts_utc": ' + ("9" * 400) + ', "price": 101.0},'
        '{"symbol": "HUG", "eval_ts_utc": "2026-12-16T14:35:00+00:00", "price": 1e25},'
        '{"symbol": "HUG", "eval_ts_utc": "2026-12-16T14:35:00+00:00", "price": 101.5}'
        "]",
        encoding="utf-8",
    )
    m_ext = run_monitor_from_manifest_dir(
        manifest_dir=mdir,
        forward_snapshots_path=snap_file,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    assert m_ext["total_alerts_ingested"] == 1
    assert m_ext["usable_denominator"] == 1
    assert m_ext["source_provenance"]["staged_tv_presets"]["skipped_malformed_rows"] == 1
    assert m_ext["source_provenance"]["staged_tv_presets"]["malformed_metadata_fields_count"] == 1
    assert m_ext["source_provenance"]["forward_snapshots_file"]["skipped_malformed_rows"] == 2
    assert m_ext["records"][0]["daily_change_pct"] is None
    assert m_ext["ingestion_degraded"] is True

    # 2) P2-3: Post-alert grand-rank outer opportunity_track/explicit_track/stops are ignored;
    #    causal wrapper (generated_at_utc <= alert_ts) applies them.
    for label, gen_ts, expected_track, expected_cls in (
        (
            "post_alert",
            "2026-12-16T15:05:00+00:00",
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "EXTENDED_ENTRY_WINNER",
        ),
        (
            "causal",
            "2026-12-16T14:35:00+00:00",
            TRACK_2_SMALL_CAP_EARLY_EXTREME,
            "TRUE_EARLY_META_TREND",
        ),
    ):
        gdir = tmp_path / f"gr_track_{label}"
        gpdir = gdir / "tv_sota_pack"
        gpdir.mkdir(parents=True)
        (gpdir / "tv_grand_rank_alerts.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": gen_ts,
                    "alerts": [
                        {
                            "symbol": "GRT",
                            "side": "BUY",
                            "opportunity_track": "TRACK_2_SMALL_CAP_EARLY_EXTREME",
                            "payload": {
                                "alert_id": f"grt-{label}",
                                "symbol": "GRT",
                                "side": "BUY",
                                "trigger_price": 12.0,
                                "stop_price": 11.8,
                                "daily_change_pct": 30.0,
                                "staged_at_utc": "2026-12-16T14:35:00+00:00",
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (gdir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": "2026-12-16T15:00:05+00:00",
                    "entries": [
                        {
                            "symbol": "GRT",
                            "last_price": 12.0,
                            "dollar_vol": 80000000.0,
                            "bar_close_utc": "2026-12-16T14:34:00+00:00",
                        }
                    ],
                    "full_market_top_movers": [
                        {
                            "symbol": "GRT",
                            "last_price": 12.30,
                            "bar_close_utc": "2026-12-16T15:00:00+00:00",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        m_grt = run_monitor_from_manifest_dir(
            manifest_dir=gdir,
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rec = m_grt["records"][0]
        assert rec["track"] == expected_track
        assert rec["classification"] == expected_cls


def test_reaudit6_p1_1_gapped_finer_series_aggregate_defers_to_nested_sibling_long_and_short() -> (
    None
):
    """Re-audit #6 P1-1: missing finer bar (start or middle gap) never lets W erase D's T3 lock."""
    # 1) LONG: Gap at the start (no [T,T+1m] bar) AND gap in the middle (no [T+1m,T+2m] bar).
    a_l = _alert(
        alert_id="gap-sib-l",
        symbol="GSBL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    a1_l = ForwardPriceSnapshot(
        symbol="GSBL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.50"),
        low=Decimal("99.90"),
        price=Decimal("100.40"),
    )
    b_start_l = ForwardPriceSnapshot(
        symbol="GSBL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("100.00"),
        high=Decimal("102.20"),
        low=Decimal("99.90"),
        price=Decimal("102.10"),
    )
    d_l = ForwardPriceSnapshot(
        symbol="GSBL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.10"),
        high=Decimal("102.30"),
        low=Decimal("101.80"),
        price=Decimal("102.00"),
    )
    d_mid_l = ForwardPriceSnapshot(
        symbol="GSBL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("100.40"),
        high=Decimal("102.30"),
        low=Decimal("100.40"),
        price=Decimal("102.00"),
    )
    n_l = ForwardPriceSnapshot(
        symbol="GSBL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("102.00"),
        high=Decimal("102.00"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    w_l = ForwardPriceSnapshot(
        symbol="GSBL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("100.00"),
        high=Decimal("102.30"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    for base_snaps, with_w_snaps in (
        ([b_start_l, d_l, n_l], [b_start_l, d_l, n_l, w_l]),
        ([a1_l, d_mid_l, n_l], [a1_l, d_mid_l, n_l, w_l]),
    ):
        m_b = build_post_alert_performance_manifest(
            alerts=[a_l],
            forward_snapshots=base_snaps,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        m_w = build_post_alert_performance_manifest(
            alerts=[a_l],
            forward_snapshots=with_w_snaps,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rb = m_b["records"][0]
        rw = m_w["records"][0]
        assert rw["stopped_out"] is True
        assert rw["realized_exit_price"] == rb["realized_exit_price"] == "101.3500"
        assert rw["highest_lossless_tier_reached"] == rb["highest_lossless_tier_reached"]
        assert rw["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
        assert rw["net_bps"] == rb["net_bps"] == "127.0000"
        assert rw["classification"] == rb["classification"] == "TRUE_EARLY_META_TREND"

    # 2) Mirror SHORT: Gap at start AND gap in middle.
    a_s = _alert(
        alert_id="gap-sib-s",
        symbol="GSBS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    a1_s = ForwardPriceSnapshot(
        symbol="GSBS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("99.50"),
        price=Decimal("99.60"),
    )
    b_start_s = ForwardPriceSnapshot(
        symbol="GSBS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("97.80"),
        price=Decimal("97.90"),
    )
    d_s = ForwardPriceSnapshot(
        symbol="GSBS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("97.90"),
        high=Decimal("98.20"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    d_mid_s = ForwardPriceSnapshot(
        symbol="GSBS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("99.60"),
        high=Decimal("99.60"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    n_s = ForwardPriceSnapshot(
        symbol="GSBS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("98.00"),
        high=Decimal("101.50"),
        low=Decimal("98.00"),
        price=Decimal("101.40"),
    )
    w_s = ForwardPriceSnapshot(
        symbol="GSBS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("100.00"),
        high=Decimal("101.50"),
        low=Decimal("97.70"),
        price=Decimal("101.40"),
    )
    for base_snaps_s, with_w_snaps_s in (
        ([b_start_s, d_s, n_s], [b_start_s, d_s, n_s, w_s]),
        ([a1_s, d_mid_s, n_s], [a1_s, d_mid_s, n_s, w_s]),
    ):
        m_b = build_post_alert_performance_manifest(
            alerts=[a_s],
            forward_snapshots=base_snaps_s,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        m_w = build_post_alert_performance_manifest(
            alerts=[a_s],
            forward_snapshots=with_w_snaps_s,
            cost_bps_per_side=Decimal("4.0"),
            generated_at_utc=FIXED_GENERATED_AT,
        )
        rb = m_b["records"][0]
        rw = m_w["records"][0]
        assert rw["stopped_out"] is True
        assert rw["realized_exit_price"] == rb["realized_exit_price"] == "98.6500"
        assert rw["highest_lossless_tier_reached"] == rb["highest_lossless_tier_reached"]
        assert rw["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
        assert rw["net_bps"] == rb["net_bps"] == "127.0000"
        assert rw["classification"] == rb["classification"] == "TRUE_EARLY_META_TREND"


def test_reaudit6_p2_decimal_overflow_micro_risk_and_same_instant_t1_lock(
    tmp_path: Path,
) -> None:
    """Re-audit #6 P2-1/2: 1e1000000 string, 1e-60 risk stop, and same-instant T1 lock."""
    # 1) P2-1: "1e1000000" decimal/int strings and 60-nine micro-risk stop never abort the run.
    mdir = tmp_path / "m_p2_1"
    pdir = mdir / "tv_sota_pack"
    pdir.mkdir(parents=True)
    micro_stop = "0." + ("9" * 60)
    (pdir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "huge-str",
                        "symbol": "HSTR",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "daily_change_pct": "1e1000000",
                        "confirm_delay_sec": "1e1000000",
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                    {
                        "alert_id": "micro-risk",
                        "symbol": "MRSK",
                        "side": "BUY",
                        "trigger_price": "1",
                        "stop_price": micro_stop,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    snap_path = tmp_path / "snaps_p2_1.json"
    snap_path.write_text(
        json.dumps(
            [
                {"symbol": "HSTR", "eval_ts_utc": "2026-12-16T14:35:00+00:00", "price": 102.0},
                {"symbol": "MRSK", "eval_ts_utc": "2026-12-16T14:35:00+00:00", "price": 2.0},
            ]
        ),
        encoding="utf-8",
    )
    m_p2 = run_monitor_from_manifest_dir(
        manifest_dir=mdir,
        forward_snapshots_path=snap_path,
        generated_at_utc=FIXED_GENERATED_AT,
    )
    by_id = {r["alert_id"]: r for r in m_p2["records"]}
    assert by_id["huge-str"]["daily_change_pct"] is None
    assert by_id["huge-str"]["confirm_delay_sec"] is None
    assert by_id["huge-str"]["classification"] == "TRUE_EARLY_META_TREND"
    assert m_p2["source_provenance"]["staged_tv_presets"]["malformed_metadata_fields_count"] == 2
    assert by_id["micro-risk"]["classification"] == "PENDING_OUTCOME"
    assert by_id["micro-risk"]["pending_reason"] == "INVALID_STOP_PRICE_GEOMETRY"

    with pytest.raises(ValueError, match="relative risk"):
        AlertEventRecord(
            alert_id="direct-micro",
            symbol="DMR",
            side="LONG",
            alert_ts_utc=BASE_TS,
            entry_price=Decimal("1"),
            stop_price=Decimal(micro_stop),
        )

    # 2) P2-2a: Quote 100.10 + clipped straddling bar closing 100.10 at T+1m (no full-OHLC
    #    sibling at T+1m) MUST NOT falsely stop out the newly armed T1 lock.
    a_qc = _alert(
        alert_id="same-ts-qc",
        symbol="STQC",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    q_t1 = _snap(symbol="STQC", eval_ts_utc=BASE_TS + timedelta(minutes=1), price=Decimal("100.10"))
    clip_t1 = ForwardPriceSnapshot(
        symbol="STQC",
        bar_open_ts_utc=BASE_TS - timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=1),
        open=Decimal("99.80"),
        high=Decimal("100.10"),
        low=Decimal("99.70"),
        price=Decimal("100.10"),
    )
    next_bar = ForwardPriceSnapshot(
        symbol="STQC",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("100.20"),
        high=Decimal("102.00"),
        low=Decimal("100.15"),
        price=Decimal("101.90"),
    )
    m_qc = build_post_alert_performance_manifest(
        alerts=[a_qc],
        forward_snapshots=[q_t1, clip_t1, next_bar],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_qc = m_qc["records"][0]
    assert rec_qc["stopped_out"] is False
    assert rec_qc["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert Decimal(rec_qc["net_bps"]) == Decimal("182.0000")

    # 3) P2-2b: Two full-OHLC siblings W [T,T+5m] and N [T+4m,T+5m] both closing at 100.10
    #    where W arms T1 MUST NOT falsely trigger close_hit_active on N.
    a_sib = _alert(
        alert_id="same-ts-sib",
        symbol="STSB",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    w_t1 = ForwardPriceSnapshot(
        symbol="STSB",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("99.80"),
        price=Decimal("100.10"),
    )
    n_t1 = ForwardPriceSnapshot(
        symbol="STSB",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("100.00"),
        high=Decimal("100.10"),
        low=Decimal("99.90"),
        price=Decimal("100.10"),
    )
    c_after = ForwardPriceSnapshot(
        symbol="STSB",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=5),
        eval_ts_utc=BASE_TS + timedelta(minutes=6),
        open=Decimal("100.20"),
        high=Decimal("102.00"),
        low=Decimal("100.15"),
        price=Decimal("101.90"),
    )
    m_sib = build_post_alert_performance_manifest(
        alerts=[a_sib],
        forward_snapshots=[w_t1, n_t1, c_after],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_sib = m_sib["records"][0]
    assert rec_sib["stopped_out"] is False
    assert rec_sib["highest_lossless_tier_reached"] == "T3_2R_LOCK_135R"
    assert Decimal(rec_sib["net_bps"]) == Decimal("182.0000")


def test_reaudit7_p1_1_aggregate_open_proves_breach_blocks_sibling_deferral_long_and_short() -> (
    None
):
    """Re-audit #7 P1-1: W.open breaching initial stop never defers to later finer bars."""
    # 1) Exact Opus 5.5 LONG repro (missing [T,T+1m], W opens at 98.80 <= stop 99.00).
    a_l = _alert(
        alert_id="open-breach-l",
        symbol="OBRL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    b_l = ForwardPriceSnapshot(
        symbol="OBRL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("99.50"),
        high=Decimal("102.20"),
        low=Decimal("99.40"),
        price=Decimal("102.10"),
    )
    d_l = ForwardPriceSnapshot(
        symbol="OBRL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.10"),
        high=Decimal("102.30"),
        low=Decimal("101.80"),
        price=Decimal("102.00"),
    )
    n_l = ForwardPriceSnapshot(
        symbol="OBRL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("102.00"),
        high=Decimal("102.00"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    w_l = ForwardPriceSnapshot(
        symbol="OBRL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("98.80"),
        high=Decimal("102.30"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    m_l = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[b_l, d_l, n_l, w_l],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_l = m_l["records"][0]
    assert rec_l["stopped_out"] is True
    assert rec_l["stopped_out_before_be10bp"] is True
    assert Decimal(rec_l["realized_exit_price"]) == Decimal("98.8000")
    assert rec_l["highest_lossless_tier_reached"] == "NONE"
    assert Decimal(rec_l["net_bps"]) == Decimal("-128.0000")
    assert Decimal(rec_l["r_multiple"]) == Decimal("-1.2800")
    assert rec_l["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    # 2) Mirror SHORT repro (missing [T,T+1m], W opens at 101.20 >= stop 101.00).
    a_s = _alert(
        alert_id="open-breach-s",
        symbol="OBRS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    b_s = ForwardPriceSnapshot(
        symbol="OBRS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("100.50"),
        high=Decimal("100.60"),
        low=Decimal("97.80"),
        price=Decimal("97.90"),
    )
    d_s = ForwardPriceSnapshot(
        symbol="OBRS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("97.90"),
        high=Decimal("98.20"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    n_s = ForwardPriceSnapshot(
        symbol="OBRS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("98.00"),
        high=Decimal("101.50"),
        low=Decimal("98.00"),
        price=Decimal("101.40"),
    )
    w_s = ForwardPriceSnapshot(
        symbol="OBRS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("101.20"),
        high=Decimal("101.50"),
        low=Decimal("97.70"),
        price=Decimal("101.40"),
    )
    m_s = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[b_s, d_s, n_s, w_s],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_s = m_s["records"][0]
    assert rec_s["stopped_out"] is True
    assert rec_s["stopped_out_before_be10bp"] is True
    assert Decimal(rec_s["realized_exit_price"]) == Decimal("101.2000")
    assert rec_s["highest_lossless_tier_reached"] == "NONE"
    assert Decimal(rec_s["net_bps"]) == Decimal("-128.0000")
    assert Decimal(rec_s["r_multiple"]) == Decimal("-1.2800")
    assert rec_s["classification"] == "POST_INCENTIVE_CHASE_TRAP"


def test_reaudit8_p1_1_bar_open_event_preempts_earlier_closing_bars_and_quotes(
    tmp_path: Path,
) -> None:
    """Re-audit #8 P1-1 & P2-1: W.open stop fires chronologically even before earlier closes."""
    # 1) LONG: N closes at T+4m BEFORE W [T,T+5m] closes; W.open=98.80 proves breach at T.
    a_l = _alert(
        alert_id="open-ev-l",
        symbol="OEVL",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    b_l = ForwardPriceSnapshot(
        symbol="OEVL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("99.50"),
        high=Decimal("102.20"),
        low=Decimal("99.40"),
        price=Decimal("102.10"),
    )
    d_l = ForwardPriceSnapshot(
        symbol="OEVL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("102.10"),
        high=Decimal("102.30"),
        low=Decimal("101.80"),
        price=Decimal("102.00"),
    )
    n_l = ForwardPriceSnapshot(
        symbol="OEVL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("102.00"),
        high=Decimal("102.00"),
        low=Decimal("98.50"),
        price=Decimal("98.60"),
    )
    e_l = ForwardPriceSnapshot(
        symbol="OEVL",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=4),
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("98.60"),
        high=Decimal("98.90"),
        low=Decimal("98.50"),
        price=Decimal("98.70"),
    )
    w_l = ForwardPriceSnapshot(
        symbol="OEVL",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("98.80"),
        high=Decimal("102.30"),
        low=Decimal("98.50"),
        price=Decimal("98.70"),
    )
    m_l = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[b_l, d_l, n_l, e_l, w_l],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_l = m_l["records"][0]
    assert rec_l["stopped_out"] is True
    assert rec_l["stopped_out_before_be10bp"] is True
    assert Decimal(rec_l["realized_exit_price"]) == Decimal("98.8000")
    assert rec_l["highest_lossless_tier_reached"] == "NONE"
    assert Decimal(rec_l["net_bps"]) == Decimal("-128.0000")
    assert Decimal(rec_l["r_multiple"]) == Decimal("-1.2800")
    assert rec_l["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    # 2) Mirror SHORT: N closes at T+4m BEFORE W [T,T+5m]; W.open=101.20 proves breach at T.
    a_s = _alert(
        alert_id="open-ev-s",
        symbol="OEVS",
        side="SHORT",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("101.00"),
        alert_ts_utc=BASE_TS,
    )
    b_s = ForwardPriceSnapshot(
        symbol="OEVS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=1),
        eval_ts_utc=BASE_TS + timedelta(minutes=2),
        open=Decimal("100.50"),
        high=Decimal("100.60"),
        low=Decimal("97.80"),
        price=Decimal("97.90"),
    )
    d_s = ForwardPriceSnapshot(
        symbol="OEVS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=2),
        eval_ts_utc=BASE_TS + timedelta(minutes=3),
        open=Decimal("97.90"),
        high=Decimal("98.20"),
        low=Decimal("97.70"),
        price=Decimal("98.00"),
    )
    n_s = ForwardPriceSnapshot(
        symbol="OEVS",
        bar_open_ts_utc=BASE_TS + timedelta(minutes=3),
        eval_ts_utc=BASE_TS + timedelta(minutes=4),
        open=Decimal("98.00"),
        high=Decimal("101.50"),
        low=Decimal("98.00"),
        price=Decimal("101.40"),
    )
    w_s = ForwardPriceSnapshot(
        symbol="OEVS",
        bar_open_ts_utc=BASE_TS,
        eval_ts_utc=BASE_TS + timedelta(minutes=5),
        open=Decimal("101.20"),
        high=Decimal("101.50"),
        low=Decimal("97.70"),
        price=Decimal("101.30"),
    )
    m_s = build_post_alert_performance_manifest(
        alerts=[a_s],
        forward_snapshots=[b_s, d_s, n_s, w_s],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_s = m_s["records"][0]
    assert rec_s["stopped_out"] is True
    assert rec_s["stopped_out_before_be10bp"] is True
    assert Decimal(rec_s["realized_exit_price"]) == Decimal("101.2000")
    assert rec_s["highest_lossless_tier_reached"] == "NONE"
    assert Decimal(rec_s["net_bps"]) == Decimal("-128.0000")
    assert Decimal(rec_s["r_multiple"]) == Decimal("-1.2800")
    assert rec_s["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    # 3) Point-quote variant: quotes at T+2m (102.10) & T+3m (101.00) + W [T,T+5m] O=98.80.
    q1 = _snap(symbol="OEVL", eval_ts_utc=BASE_TS + timedelta(minutes=2), price=Decimal("102.10"))
    q2 = _snap(symbol="OEVL", eval_ts_utc=BASE_TS + timedelta(minutes=3), price=Decimal("101.00"))
    m_q = build_post_alert_performance_manifest(
        alerts=[a_l],
        forward_snapshots=[q1, q2, w_l],
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_q = m_q["records"][0]
    assert rec_q["stopped_out"] is True
    assert Decimal(rec_q["realized_exit_price"]) == Decimal("98.8000")
    assert rec_q["highest_lossless_tier_reached"] == "NONE"
    assert Decimal(rec_q["net_bps"]) == Decimal("-128.0000")
    assert rec_q["classification"] == "POST_INCENTIVE_CHASE_TRAP"

    # 4) P2-1: Partial bar from priority-0 file never displaces complete bar for same interval.
    a_p2 = _alert(
        alert_id="complete-wins",
        symbol="CMPW",
        side="LONG",
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        alert_ts_utc=BASE_TS,
    )
    fwd_file = tmp_path / "fwd_partial_vs_complete.json"
    fwd_file.write_text(
        json.dumps(
            [
                {
                    "symbol": "CMPW",
                    "bar_open_ts_utc": "2026-12-16T14:30:00+00:00",
                    "eval_ts_utc": "2026-12-16T14:35:00+00:00",
                    "high": 100.50,
                    "price": 100.20,
                },
                {
                    "symbol": "CMPW",
                    "source": "vendor",
                    "bar_open_ts_utc": "2026-12-16T14:30:00+00:00",
                    "eval_ts_utc": "2026-12-16T14:35:00+00:00",
                    "open": 100.00,
                    "high": 100.50,
                    "low": 98.50,
                    "price": 100.20,
                },
            ]
        ),
        encoding="utf-8",
    )
    snaps = load_forward_snapshots_file(fwd_file)
    m_p2 = build_post_alert_performance_manifest(
        alerts=[a_p2],
        forward_snapshots=snaps,
        cost_bps_per_side=Decimal("4.0"),
        generated_at_utc=FIXED_GENERATED_AT,
    )
    rec_p2 = m_p2["records"][0]
    assert rec_p2["stopped_out"] is True
    assert Decimal(rec_p2["realized_exit_price"]) == Decimal("99.0000")
    assert Decimal(rec_p2["net_bps"]) == Decimal("-108.0000")


def test_w7_r6_p1_4_exact_eval_ts_ns_preserved_and_plus_1ns_future_rejected(
    tmp_path: Path,
) -> None:
    """W7 R6 P1-4: Preserve exact integer eval_ts_ns and reject generated_at_ns + 1 ns."""
    gen_dt = FIXED_GENERATED_AT  # 2026-12-16T16:00:00+00:00
    gen_ns = pam._dt_to_epoch_ns(gen_dt)
    alert_ns = pam._dt_to_epoch_ns(BASE_TS)  # 2026-12-16T14:30:00+00:00

    # 1) Normal exact boundary (generated_at_ns + 0 ns) and in-window sub-us (+7 ns) grade usable.
    normal_jsonl = tmp_path / "normal_ns.jsonl"
    normal_jsonl.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (
                {"symbol": "EXACT", "eval_ts_ns": gen_ns, "price": "104.00"},
                {"symbol": "SUBUS", "eval_ts_ns": alert_ns + 60_000_000_007, "price": "103.50"},
            )
        ),
        encoding="utf-8",
    )
    normal_snaps = load_forward_snapshots_file(normal_jsonl)
    assert [s.eval_ts_ns for s in normal_snaps] == [gen_ns, alert_ns + 60_000_000_007]
    m_ok = build_post_alert_performance_manifest(
        alerts=[
            _alert(alert_id="a-exact", symbol="EXACT", alert_ts_utc=BASE_TS),
            _alert(alert_id="a-subus", symbol="SUBUS", alert_ts_utc=BASE_TS),
        ],
        forward_snapshots=normal_snaps,
        min_horizon_sec=60,
        generated_at_utc=gen_dt,
    )
    assert m_ok["usable_denominator"] == 2
    assert m_ok["causal_rejected_alerts_count"] == 0
    by_ok = {r["alert_id"]: r for r in m_ok["records"]}
    assert by_ok["a-exact"]["future_clock_rejected_bars_count"] == 0
    assert by_ok["a-subus"]["eval_ts_utc"] == "2026-12-16T14:31:00.000000007+00:00"

    # 2) Adversarial +1 ns counterexamples across all input representations MUST be rejected.
    plus1_iso = "2026-12-16T16:00:00.000000001+00:00"
    plus1_cases: list[tuple[str, dict[str, Any]]] = [
        ("ns_only", {"symbol": "FUT1", "eval_ts_ns": gen_ns + 1, "price": "105.00"}),
        (
            "iso_and_ns",
            {
                "symbol": "FUT2",
                "eval_ts_utc": plus1_iso,
                "eval_ts_ns": gen_ns + 1,
                "price": "105.00",
            },
        ),
        ("iso_only", {"symbol": "FUT3", "eval_ts_utc": plus1_iso, "price": "105.00"}),
        ("int_in_utc", {"symbol": "FUT4", "eval_ts_utc": gen_ns + 1, "price": "105.00"}),
        (
            "offset_iso",
            {
                "symbol": "FUT5",
                "eval_ts_utc": "2026-12-16T11:00:00.000000001-05:00",
                "price": "105.00",
            },
        ),
    ]
    plus1_jsonl = tmp_path / "plus1_future.jsonl"
    plus1_jsonl.write_text(
        "".join(json.dumps(row) + "\n" for _, row in plus1_cases),
        encoding="utf-8",
    )
    plus1_snaps = load_forward_snapshots_file(plus1_jsonl)
    assert len(plus1_snaps) == len(plus1_cases)
    assert all(s.eval_ts_ns == gen_ns + 1 for s in plus1_snaps)
    m_fut = build_post_alert_performance_manifest(
        alerts=[
            _alert(alert_id=f"a-{label}", symbol=row["symbol"], alert_ts_utc=BASE_TS)
            for label, row in plus1_cases
        ],
        forward_snapshots=plus1_snaps,
        generated_at_utc=gen_dt,
    )
    assert m_fut["usable_denominator"] == 0
    assert m_fut["causal_rejected_alerts_count"] == len(plus1_cases)
    for rec in m_fut["records"]:
        assert rec["causal_rejected"] is True
        assert rec["causal_rejected_bars_count"] == 1
        assert rec["future_clock_rejected_bars_count"] == 1
        assert rec["pending_reason"] == "FUTURE_CLOCK_SNAPSHOT_REJECTED_NO_FORWARD_HORIZON"

    # 3) Parquet int64 eval_ts_ns (+0 ns valid vs +1 ns future) preserves exact ns.
    pq_path = tmp_path / "plus1_future.parquet"
    pl.DataFrame(
        {
            "symbol": ["PQOK", "PQFUT"],
            "eval_ts_utc": [None, None],
            "eval_ts_ns": [gen_ns, gen_ns + 1],
            "price": [104.0, 105.0],
        },
        schema={
            "symbol": pl.Utf8,
            "eval_ts_utc": pl.Utf8,
            "eval_ts_ns": pl.Int64,
            "price": pl.Float64,
        },
    ).write_parquet(pq_path)
    pq_snaps = load_forward_snapshots_file(pq_path)
    assert [s.eval_ts_ns for s in pq_snaps] == [gen_ns, gen_ns + 1]
    m_pq = build_post_alert_performance_manifest(
        alerts=[
            _alert(alert_id="pq-ok", symbol="PQOK", alert_ts_utc=BASE_TS),
            _alert(alert_id="pq-fut", symbol="PQFUT", alert_ts_utc=BASE_TS),
        ],
        forward_snapshots=pq_snaps,
        generated_at_utc=gen_dt,
    )
    assert m_pq["usable_denominator"] == 1
    assert m_pq["causal_rejected_alerts_count"] == 1

    # 4) Co-located +0 ns and +1 ns snapshots for the same symbol never collide on dedup,
    #    and +1 ns beyond max_horizon_sec is excluded fail-closed.
    coloc_jsonl = tmp_path / "colocated_and_horizon.jsonl"
    coloc_jsonl.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (
                {"symbol": "COLOC", "eval_ts_ns": gen_ns, "price": "104.00"},
                {"symbol": "COLOC", "eval_ts_ns": gen_ns + 1, "price": "199.00"},
                {"symbol": "OVRH", "eval_ts_ns": alert_ns + 3600_000_000_001, "price": "150.00"},
            )
        ),
        encoding="utf-8",
    )
    coloc_snaps = load_forward_snapshots_file(coloc_jsonl)
    m_coloc = build_post_alert_performance_manifest(
        alerts=[
            _alert(
                alert_id="a-coloc",
                symbol="COLOC",
                alert_ts_utc=BASE_TS + timedelta(minutes=30),
            ),
            _alert(alert_id="a-ovrh", symbol="OVRH", alert_ts_utc=BASE_TS),
        ],
        forward_snapshots=coloc_snaps,
        max_horizon_sec=3600,
        generated_at_utc=gen_dt,
    )
    by_coloc = {r["alert_id"]: r for r in m_coloc["records"]}
    assert m_coloc["usable_denominator"] == 1
    assert Decimal(by_coloc["a-coloc"]["eval_price"]) == Decimal("104.0000")
    assert by_coloc["a-coloc"]["future_clock_rejected_bars_count"] == 1
    assert by_coloc["a-ovrh"]["over_horizon_bars_excluded_count"] == 1
    assert by_coloc["a-ovrh"]["pending_reason"] == "HORIZON_EXPIRED_NO_IN_WINDOW_QUOTE"

    # 5) ForwardPriceSnapshot rejects inconsistent or bool eval_ts_ns fail-closed.
    with pytest.raises(CausalGuardViolationError):
        ForwardPriceSnapshot(
            symbol="BADNS",
            eval_ts_utc=gen_dt,
            price=Decimal("100.00"),
            eval_ts_ns=gen_ns + 1_000,
        )
    with pytest.raises(CausalGuardViolationError):
        ForwardPriceSnapshot(
            symbol="BADBOOL",
            eval_ts_utc=gen_dt,
            price=Decimal("100.00"),
            eval_ts_ns=cast(int, False),
        )


def test_w7_r6_p2_2_explicit_falsy_ts_fields_never_fall_back_to_eval_ts_ns(
    tmp_path: Path,
) -> None:
    """W7 R6 P2-2: Explicit False/0/empty/invalid ts fields fail closed instead of falling back."""
    valid_dt = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)
    valid_iso = valid_dt.isoformat()
    valid_ns = pam._dt_to_epoch_ns(valid_dt)
    valid_open_ns = valid_ns - 60_000_000_000

    valid_rows: list[dict[str, Any]] = [
        {"symbol": "OK_NS_ONLY", "eval_ts_ns": valid_ns, "price": "101.00"},
        {"symbol": "OK_NULL_UTC", "eval_ts_utc": None, "eval_ts_ns": valid_ns, "price": "102.00"},
        {"symbol": "OK_ALIAS", "bar_close_utc": valid_iso, "price": "103.00"},
        {
            "symbol": "OK_OPEN_NS",
            "eval_ts_utc": valid_iso,
            "bar_open_ts_ns": valid_open_ns,
            "open": "100.00",
            "high": "104.00",
            "low": "99.50",
            "price": "103.50",
        },
    ]
    bad_rows: list[dict[str, Any]] = [
        {"symbol": "BAD_FALSE", "eval_ts_utc": False, "eval_ts_ns": valid_ns, "price": "100.0"},
        {"symbol": "BAD_TRUE", "eval_ts_utc": True, "eval_ts_ns": valid_ns, "price": "100.0"},
        {"symbol": "BAD_ZERO", "eval_ts_utc": 0, "eval_ts_ns": valid_ns, "price": "100.0"},
        {"symbol": "BAD_ZERO_F", "eval_ts_utc": 0.0, "eval_ts_ns": valid_ns, "price": "100.0"},
        {"symbol": "BAD_EMPTY", "eval_ts_utc": "", "eval_ts_ns": valid_ns, "price": "100.0"},
        {"symbol": "BAD_LIST", "eval_ts_utc": [], "eval_ts_ns": valid_ns, "price": "100.0"},
        {"symbol": "BAD_DICT", "eval_ts_utc": {}, "eval_ts_ns": valid_ns, "price": "100.0"},
        {
            "symbol": "BAD_FALSE_ALIAS",
            "eval_ts_utc": False,
            "bar_close_utc": valid_iso,
            "price": "100.0",
        },
        {"symbol": "BAD_ZERO_TS", "eval_ts_utc": 0, "ts_utc": valid_iso, "price": "100.0"},
        {"symbol": "BAD_NS_FALSE", "eval_ts_utc": valid_iso, "eval_ts_ns": False, "price": "100.0"},
        {"symbol": "BAD_NS_ZERO", "eval_ts_utc": valid_iso, "eval_ts_ns": 0, "price": "100.0"},
        {"symbol": "BAD_NS_EMPTY", "eval_ts_utc": valid_iso, "eval_ts_ns": "", "price": "100.0"},
        {
            "symbol": "BAD_OPEN_FALSE",
            "eval_ts_utc": valid_iso,
            "bar_open_ts_utc": False,
            "bar_open_ts_ns": valid_open_ns,
            "price": "100.0",
        },
        {
            "symbol": "BAD_OPEN_ZERO",
            "eval_ts_utc": valid_iso,
            "bar_open_ts_utc": 0,
            "bar_open_ts_ns": valid_open_ns,
            "price": "100.0",
        },
        {
            "symbol": "BAD_OPEN_EMPTY",
            "eval_ts_utc": valid_iso,
            "bar_open_ts_utc": "",
            "price": "100.0",
        },
        {
            "symbol": "BAD_OPEN_NS_FALSE",
            "eval_ts_utc": valid_iso,
            "bar_open_ts_ns": False,
            "price": "100.0",
        },
    ]

    snap_file = tmp_path / "falsy_ts_mix.jsonl"
    snap_file.write_text(
        "".join(json.dumps(r) + "\n" for r in [*bad_rows, *valid_rows]),
        encoding="utf-8",
    )
    loaded, meta = pam._load_forward_snapshots_with_meta(snap_file)
    assert meta["raw_rows_seen"] == len(bad_rows) + len(valid_rows)
    assert meta["snapshots_loaded"] == len(valid_rows)
    assert meta["skipped_malformed_rows"] == len(bad_rows)
    assert [s.symbol for s in loaded] == [r["symbol"] for r in valid_rows]

    # append_forward_snapshot_records also refuses explicit False/0/"" fail-closed.
    out_jsonl = tmp_path / "falsy_append.jsonl"
    for bad in bad_rows[:6]:
        with pytest.raises(CausalGuardViolationError):
            append_forward_snapshot_records(records=[bad], out_path=out_jsonl)
    assert not out_jsonl.exists()


def test_w7_r6_p2_3_boundary_iso_overflow_rejects_record_and_keeps_loading(
    tmp_path: Path,
) -> None:
    """W7 R6 P2-3: Boundary ISO OverflowError rejects only the bad record and keeps loading."""
    valid_dt = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)
    valid_ns = pam._dt_to_epoch_ns(valid_dt)

    rows: list[dict[str, Any]] = [
        {"symbol": "GOOD1", "eval_ts_utc": "2026-12-16T15:00:00+00:00", "price": "101.00"},
        {
            "symbol": "UFLOW_NS",
            "eval_ts_utc": "0001-01-01T00:00:00+01:00",
            "eval_ts_ns": valid_ns,
            "price": "100.00",
        },
        {"symbol": "UFLOW_PLAIN", "eval_ts_utc": "0001-01-01T00:00:00+01:00", "price": "100.00"},
        {
            "symbol": "OFLOW_NS",
            "eval_ts_utc": "9999-12-31T23:59:59-01:00",
            "eval_ts_ns": valid_ns,
            "price": "100.00",
        },
        {
            "symbol": "UFLOW_MIN",
            "eval_ts_utc": "0001-01-01T00:00+01:00",
            "eval_ts_ns": valid_ns,
            "price": "100.00",
        },
        {
            "symbol": "UFLOW_OPEN",
            "eval_ts_utc": "2026-12-16T15:00:00+00:00",
            "bar_open_ts_utc": "0001-01-01T00:00:00+01:00",
            "bar_open_ts_ns": valid_ns - 60_000_000_000,
            "price": "100.00",
        },
        {"symbol": "GOOD2", "eval_ts_ns": valid_ns + 5, "price": "102.50"},
    ]
    jsonl_path = tmp_path / "boundary_overflow.jsonl"
    jsonl_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    loaded, meta = pam._load_forward_snapshots_with_meta(jsonl_path)
    assert meta["raw_rows_seen"] == 7
    assert meta["snapshots_loaded"] == 2
    assert meta["skipped_malformed_rows"] == 5
    assert [s.symbol for s in loaded] == ["GOOD1", "GOOD2"]
    assert loaded[1].eval_ts_ns == valid_ns + 5

    # append_forward_snapshot_records maps boundary OverflowError to CausalGuardViolationError.
    out_path = tmp_path / "boundary_append.jsonl"
    for bad_iso in (
        "0001-01-01T00:00:00+01:00",
        "9999-12-31T23:59:59-01:00",
        "0001-01-01T00:00+01:00",
    ):
        with pytest.raises(CausalGuardViolationError):
            append_forward_snapshot_records(
                records=[{"symbol": "OVF", "eval_ts_utc": bad_iso, "price": "100.00"}],
                out_path=out_path,
            )
    assert not out_path.exists()


def test_w7_r6_p2_4_jsonl_splits_strictly_on_lf_blocking_vt_ls_injection(
    tmp_path: Path,
) -> None:
    """W7 R6 P2-4: JSONL splits strictly on LF (+ optional trailing CR), blocking \\v/U+2028."""
    rec_a = {"symbol": "NVDA", "eval_ts_utc": "2026-12-16T15:00:00+00:00", "price": "101.00"}
    rec_b = {"symbol": "AMD", "eval_ts_utc": "2026-12-16T15:05:00+00:00", "price": "102.00"}
    rec_ls_str = {
        "symbol": "MSFT",
        "eval_ts_utc": "2026-12-16T15:10:00+00:00",
        "price": "103.00",
        "source": "feed\u2028v1",
    }

    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{repo_src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_src

    # 1) Normal CRLF (\r\n) JSONL and literal U+2028 inside a JSON string value succeed cleanly.
    crlf_out = tmp_path / "crlf_out.jsonl"
    crlf_payload = (
        json.dumps(rec_ls_str, ensure_ascii=False) + "\r\n" + json.dumps(rec_b) + "\r\n"
    ).encode("utf-8")
    proc_ok = subprocess.run(
        [
            sys.executable,
            "-O",
            "-m",
            "tier0_sota.tv.post_alert_performance_monitor",
            "--write-forward-snapshots",
            str(crlf_out),
        ],
        input=crlf_payload,
        capture_output=True,
        check=False,
        env=env,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr.decode("utf-8", errors="replace")
    ok_summary = json.loads(proc_ok.stdout.decode("utf-8"))
    assert ok_summary["written_count"] == 2
    reloaded = load_forward_snapshots_file(crlf_out)
    assert [s.symbol for s in reloaded] == ["MSFT", "AMD"]
    assert reloaded[0].source == "feed\u2028v1"

    # Also verify load_forward_snapshots_file reads literal U+2028 in a raw .jsonl string cleanly.
    raw_ls_file = tmp_path / "raw_ls_in_string.jsonl"
    raw_ls_file.write_bytes(crlf_payload)
    raw_ls_snaps = load_forward_snapshots_file(raw_ls_file)
    assert [s.symbol for s in raw_ls_snaps] == ["MSFT", "AMD"]
    assert raw_ls_snaps[0].source == "feed\u2028v1"

    # 2) Adversarial record injection using \v, U+2028, U+2029, or bare \r MUST fail closed
    #    across CLI stdin, load_forward_snapshots_file, --snapshot-input, and existing JSONL.
    for label, sep in (("vt", "\v"), ("ls", "\u2028"), ("ps", "\u2029"), ("bare_cr", "\r")):
        poisoned_text = f"{json.dumps(rec_a)}{sep}{json.dumps(rec_b)}\n"
        poisoned_bytes = poisoned_text.encode("utf-8")

        # 2a) CLI stdin --write-forward-snapshots must reject fail-closed without creating output.
        bad_stdin_out = tmp_path / f"bad_stdin_{label}.jsonl"
        proc_bad = subprocess.run(
            [
                sys.executable,
                "-O",
                "-m",
                "tier0_sota.tv.post_alert_performance_monitor",
                "--write-forward-snapshots",
                str(bad_stdin_out),
            ],
            input=poisoned_bytes,
            capture_output=True,
            check=False,
            env=env,
        )
        stderr_txt = proc_bad.stderr.decode("utf-8", errors="replace")
        assert proc_bad.returncode != 0 and "malformed JSON" in stderr_txt, stderr_txt
        assert not bad_stdin_out.exists()

        # 2b) load_forward_snapshots_file must fail closed (never split/inject 2 records).
        poisoned_file = tmp_path / f"poisoned_{label}.jsonl"
        poisoned_file.write_bytes(poisoned_bytes)
        with pytest.raises(json.JSONDecodeError):
            load_forward_snapshots_file(poisoned_file)

        # 2c) _load_raw_snapshot_inputs must fail closed.
        with pytest.raises(json.JSONDecodeError):
            pam._load_raw_snapshot_inputs(poisoned_file)

        # 2d) append_forward_snapshot_records on poisoned existing file must fail closed.
        with pytest.raises(CausalGuardViolationError, match="malformed JSON"):
            append_forward_snapshot_records(records=[rec_a], out_path=poisoned_file)


def test_w7_r7_p1_b_exact_ns_across_hour_offset_weekdate_polars_and_movers(
    tmp_path: Path,
) -> None:
    """W7 R7 P1-B: Preserve exact ns across hour offsets, Polars Datetime('ns'), and movers."""
    gen_dt = FIXED_GENERATED_AT  # 2026-12-16T16:00:00+00:00
    gen_ns = pam._dt_to_epoch_ns(gen_dt)
    alert_ns = pam._dt_to_epoch_ns(BASE_TS)  # 2026-12-16T14:30:00+00:00

    # 1) Hour-only offsets ([+-]HH): exact boundary passes, +1 ns future fails closed.
    hour_rows: list[dict[str, Any]] = [
        {"symbol": "HR_OK_Z", "eval_ts_utc": "2026-12-16T16:00:00+00", "price": "104.00"},
        {
            "symbol": "HR_OK_NY",
            "eval_ts_utc": "2026-12-16T11:00:00.000000000-05",
            "price": "104.50",
        },
        {
            "symbol": "HR_FUT_00",
            "eval_ts_utc": "2026-12-16T16:00:00.000000001+00",
            "price": "199.00",
        },
        {
            "symbol": "HR_FUT_05",
            "eval_ts_utc": "2026-12-16T11:00:00.000000001-05",
            "price": "199.00",
        },
        {
            "symbol": "HR_FUT_BASIC",
            "eval_ts_utc": "20261216T160000.000000001+00",
            "price": "199.00",
        },
        {
            "symbol": "HR_FUT_COMMA",
            "eval_ts_utc": "2026-12-16T16:00:00,000000001+00",
            "price": "199.00",
        },
    ]
    hour_jsonl = tmp_path / "hour_offsets.jsonl"
    hour_jsonl.write_text("".join(json.dumps(r) + "\n" for r in hour_rows), encoding="utf-8")
    hour_snaps = load_forward_snapshots_file(hour_jsonl)
    by_sym_hr = {s.symbol: s for s in hour_snaps}
    assert by_sym_hr["HR_OK_Z"].eval_ts_ns == gen_ns
    assert by_sym_hr["HR_OK_NY"].eval_ts_ns == gen_ns
    for fut_sym in ("HR_FUT_00", "HR_FUT_05", "HR_FUT_BASIC", "HR_FUT_COMMA"):
        assert by_sym_hr[fut_sym].eval_ts_ns == gen_ns + 1

    # append_forward_snapshot_records also preserves exact +1 ns for hour-only offset ISO.
    appended_hr = tmp_path / "appended_hr.jsonl"
    append_forward_snapshot_records(records=[hour_rows[2]], out_path=appended_hr)
    reloaded_hr = load_forward_snapshots_file(appended_hr)
    assert len(reloaded_hr) == 1
    assert reloaded_hr[0].eval_ts_ns == gen_ns + 1

    m_hr = build_post_alert_performance_manifest(
        alerts=[
            _alert(alert_id=f"a-{r['symbol']}", symbol=r["symbol"], alert_ts_utc=BASE_TS)
            for r in hour_rows
        ],
        forward_snapshots=hour_snaps,
        generated_at_utc=gen_dt,
    )
    assert m_hr["usable_denominator"] == 2
    assert m_hr["causal_rejected_alerts_count"] == 4
    by_id_hr = {r["alert_id"]: r for r in m_hr["records"]}
    for fut_sym in ("HR_FUT_00", "HR_FUT_05", "HR_FUT_BASIC", "HR_FUT_COMMA"):
        rec = by_id_hr[f"a-{fut_sym}"]
        assert rec["causal_rejected"] is True
        assert rec["future_clock_rejected_bars_count"] == 1
        assert rec["pending_reason"] == "FUTURE_CLOCK_SNAPSHOT_REJECTED_NO_FORWARD_HORIZON"

    # 2) ISO week-dates with +1 ns, malformed offsets, and >9 fractional digits fail closed
    #    (never fall back to datetime.fromisoformat truncation).
    bad_iso_values = (
        "2026-W51-3T16:00:00.000000001Z",
        "2026W513T160000.000000001+00:00",
        "2026-W51-3T16:00:00,000000001+00",
        "2026-12-16T16:00:00.000000001+24",
        "2026-12-16T16:00:00.000000001+00:60",
        "2026-12-16T16:00:00.000000001+00:00:01",
        "2026-12-16T16:00:00.0000000001+00",
    )
    bad_iso_jsonl = tmp_path / "bad_iso_weekdate_and_offsets.jsonl"
    bad_iso_jsonl.write_text(
        "".join(
            json.dumps({"symbol": f"BAD{i}", "eval_ts_utc": raw_iso, "price": "105.00"}) + "\n"
            for i, raw_iso in enumerate(bad_iso_values)
        ),
        encoding="utf-8",
    )
    bad_loaded, bad_meta = pam._load_forward_snapshots_with_meta(bad_iso_jsonl)
    assert bad_loaded == []
    assert bad_meta["skipped_malformed_rows"] == len(bad_iso_values)

    bad_append_path = tmp_path / "bad_iso_append.jsonl"
    for raw_iso in bad_iso_values:
        with pytest.raises(CausalGuardViolationError):
            append_forward_snapshot_records(
                records=[{"symbol": "BAD", "eval_ts_utc": raw_iso, "price": "105.00"}],
                out_path=bad_append_path,
            )
        with pytest.raises(CausalGuardViolationError):
            ForwardPriceSnapshot(
                symbol="BAD",
                eval_ts_utc=cast(datetime, raw_iso),
                price=Decimal("105.00"),
            )
        with pytest.raises(CausalGuardViolationError):
            AlertEventRecord(
                alert_id="bad-iso-alert",
                symbol="BAD",
                side="LONG",
                alert_ts_utc=cast(datetime, raw_iso),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("99.00"),
            )
    assert not bad_append_path.exists()

    # 3) Polars Datetime("ns", "UTC") & Datetime("ns", "America/New_York") Parquet frames
    #    preserve exact sub-us ns (no .to_dicts() truncation), while naive Datetime("ns", None)
    #    still fails closed.
    pq_ns_path = tmp_path / "polars_dt_ns_utc.parquet"
    pl.DataFrame(
        {
            "symbol": ["PL_OK", "PL_FUT"],
            "eval_ts_utc": pl.Series([gen_ns, gen_ns + 1], dtype=pl.Datetime("ns", "UTC")),
            "bar_open_ts_utc": pl.Series(
                [alert_ns + 1, alert_ns + 1], dtype=pl.Datetime("ns", "UTC")
            ),
            "open": [100.5, 100.5],
            "high": [105.0, 199.0],
            "low": [100.0, 100.0],
            "price": [104.0, 199.0],
        }
    ).write_parquet(pq_ns_path)
    pq_snaps = load_forward_snapshots_file(pq_ns_path)
    by_pq = {s.symbol: s for s in pq_snaps}
    assert by_pq["PL_OK"].eval_ts_ns == gen_ns
    assert by_pq["PL_OK"].bar_open_ts_ns == alert_ns + 1
    assert by_pq["PL_FUT"].eval_ts_ns == gen_ns + 1

    m_pq = build_post_alert_performance_manifest(
        alerts=[
            _alert(alert_id="a-pl-ok", symbol="PL_OK", alert_ts_utc=BASE_TS),
            _alert(alert_id="a-pl-fut", symbol="PL_FUT", alert_ts_utc=BASE_TS),
        ],
        forward_snapshots=pq_snaps,
        generated_at_utc=gen_dt,
    )
    assert m_pq["usable_denominator"] == 1
    assert m_pq["causal_rejected_alerts_count"] == 1
    by_pq_rec = {r["alert_id"]: r for r in m_pq["records"]}
    assert by_pq_rec["a-pl-fut"]["future_clock_rejected_bars_count"] == 1
    assert (
        by_pq_rec["a-pl-fut"]["pending_reason"]
        == "FUTURE_CLOCK_SNAPSHOT_REJECTED_NO_FORWARD_HORIZON"
    )

    # Polars non-UTC tz-aware Datetime("ns", "America/New_York") also preserves +1 ns.
    pq_ny_path = tmp_path / "polars_dt_ns_ny.parquet"
    pl.DataFrame(
        {
            "symbol": ["PL_NY_FUT"],
            "eval_ts_utc": pl.Series(
                [gen_ns + 1], dtype=pl.Datetime("ns", "UTC")
            ).dt.convert_time_zone("America/New_York"),
            "price": [199.0],
        }
    ).write_parquet(pq_ny_path)
    ny_snaps = load_forward_snapshots_file(pq_ny_path)
    assert len(ny_snaps) == 1
    assert ny_snaps[0].eval_ts_ns == gen_ns + 1

    # _load_raw_snapshot_inputs (--snapshot-input) + append_forward_snapshot_records preserve ns.
    raw_pq_rows = pam._load_raw_snapshot_inputs(pq_ns_path)
    pq_appended = tmp_path / "polars_appended.jsonl"
    append_forward_snapshot_records(records=raw_pq_rows, out_path=pq_appended)
    pq_reloaded = load_forward_snapshots_file(pq_appended)
    assert {s.symbol: s.eval_ts_ns for s in pq_reloaded} == {
        "PL_OK": gen_ns,
        "PL_FUT": gen_ns + 1,
    }

    # Naive Polars Datetime("ns", None) MUST still fail closed (never treated as UTC).
    pq_naive_path = tmp_path / "polars_dt_ns_naive.parquet"
    pl.DataFrame(
        {
            "symbol": ["PL_NAIVE"],
            "eval_ts_utc": pl.Series([gen_ns], dtype=pl.Datetime("ns", None)),
            "price": [104.0],
        }
    ).write_parquet(pq_naive_path)
    naive_loaded, naive_meta = pam._load_forward_snapshots_with_meta(pq_naive_path)
    assert naive_loaded == []
    assert naive_meta["skipped_malformed_rows"] == 1

    # 4) Movers manifest quote ingestion preserves exact +1 ns (and rejects week-dates).
    mdir = tmp_path / "movers_ns_dir"
    pdir = mdir / "tv_sota_pack"
    pdir.mkdir(parents=True)
    (pdir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": f"m-{sym}",
                        "symbol": sym,
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": "2026-12-16T14:30:00+00:00",
                    }
                    for sym in ("MOV_OK", "MOV_FUT_Z", "MOV_FUT_HR", "MOV_CTX_LEAK")
                ]
            }
        ),
        encoding="utf-8",
    )
    (mdir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-16T16:00:00.000000001+00",
                "entries": [
                    {
                        "symbol": "MOV_OK",
                        "last_price": 104.0,
                        "quote_ts_utc": "2026-12-16T16:00:00+00",
                    },
                    {
                        "symbol": "MOV_FUT_Z",
                        "last_price": 199.0,
                        "quote_ts_utc": "2026-12-16T16:00:00.000000001Z",
                    },
                    {
                        "symbol": "MOV_FUT_HR",
                        "last_price": 199.0,
                        "bar_close_utc": "2026-12-16T16:00:00.000000001+00",
                    },
                    {
                        "symbol": "MOV_WEEK",
                        "last_price": 199.0,
                        "quote_ts_utc": "2026-W51-3T16:00:00.000000001Z",
                    },
                    {
                        "symbol": "MOV_CTX_LEAK",
                        "last_price": 101.0,
                        "stage": "PARABOLIC_CLIMAX_SURGE",
                        "quote_ts_utc": "2026-12-16T14:30:00.000000001Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    m_mov = run_monitor_from_manifest_dir(
        manifest_dir=mdir,
        generated_at_utc=gen_dt,
    )
    mov_meta = m_mov["source_provenance"]["live_whole_market_movers_manifest"]
    assert mov_meta["generated_at_utc"] == "2026-12-16T16:00:00.000000001+00:00"
    assert mov_meta["malformed_rows_quarantined"] == 1
    by_mov = {r["alert_id"]: r for r in m_mov["records"]}
    assert by_mov["m-MOV_OK"]["classification"] != "PENDING_OUTCOME"
    for fut_id in ("m-MOV_FUT_Z", "m-MOV_FUT_HR"):
        assert by_mov[fut_id]["causal_rejected"] is True
        assert by_mov[fut_id]["future_clock_rejected_bars_count"] == 1
        assert (
            by_mov[fut_id]["pending_reason"] == "FUTURE_CLOCK_SNAPSHOT_REJECTED_NO_FORWARD_HORIZON"
        )
    # Mover context +1 ns after alert MUST NOT attach onto MOV_CTX_LEAK.
    assert by_mov["m-MOV_CTX_LEAK"]["mover_context_status"] == "OMITTED_POST_ALERT_LOOKAHEAD"
    assert by_mov["m-MOV_CTX_LEAK"]["stage"] is None


def test_w7_r7_p1_c_alert_ts_ns_blocks_pre_alert_sub_us_stop_trigger(tmp_path: Path) -> None:
    """W7 R7 P1-C: Preserve exact alert_ts_ns so pre-alert sub-us quotes never trigger stops."""
    alert_base_dt = datetime(2026, 12, 16, 15, 58, 0, tzinfo=UTC)
    alert_base_ns = pam._dt_to_epoch_ns(alert_base_dt)
    alert_9ns_iso = "2026-12-16T15:58:00.000000009Z"
    pre_alert_5ns_iso = "2026-12-16T15:58:00.000000005Z"
    post_alert_10ns_iso = "2026-12-16T15:58:00.000000010Z"
    gen_dt = FIXED_GENERATED_AT  # 2026-12-16T16:00:00+00:00
    gen_ns = pam._dt_to_epoch_ns(gen_dt)

    # 1) Exact #516 causal regression reproducer:
    #    alert at 15:58:00.000000009Z vs pre-alert quote at 15:58:00.000000005Z (4 ns BEFORE alert!)
    alert_from_iso = AlertEventRecord(
        alert_id="r7-p1c-iso",
        symbol="NVDA",
        side="LONG",
        alert_ts_utc=cast(datetime, alert_9ns_iso),
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        source="staged_tv_presets",
        stage="EARLY_STAGE_IGNITION",
        early_ignition_detected=True,
        liquidity_tier="LARGE_CAP_LIQUID",
        dollar_vol=Decimal("200000000"),
    )
    assert alert_from_iso.alert_ts_ns == alert_base_ns + 9

    alert_from_dt_ns = AlertEventRecord(
        alert_id="r7-p1c-dtns",
        symbol="AMD",
        side="LONG",
        alert_ts_utc=alert_base_dt,
        alert_ts_ns=alert_base_ns + 9,
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        source="staged_tv_presets",
        stage="EARLY_STAGE_IGNITION",
        early_ignition_detected=True,
        liquidity_tier="LARGE_CAP_LIQUID",
        dollar_vol=Decimal("200000000"),
    )
    assert alert_from_dt_ns.alert_ts_ns == alert_base_ns + 9

    # Default alert_ts_ns when omitted equals _dt_to_epoch_ns(alert_ts_utc).
    default_alert = _alert(alert_id="r7-default-ns", symbol="MSFT", alert_ts_utc=alert_base_dt)
    assert default_alert.alert_ts_ns == alert_base_ns

    snaps_repro = [
        # 4 ns BEFORE alert at 95.00 -> MUST be rejected as pre-alert lookahead, NEVER stop out!
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=cast(datetime, pre_alert_5ns_iso),
            price=Decimal("95.00"),
        ),
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=gen_dt,
            price=Decimal("102.00"),
        ),
        ForwardPriceSnapshot(
            symbol="AMD",
            eval_ts_utc=alert_base_dt,
            eval_ts_ns=alert_base_ns + 5,
            price=Decimal("95.00"),
        ),
        ForwardPriceSnapshot(
            symbol="AMD",
            eval_ts_utc=gen_dt,
            price=Decimal("102.00"),
        ),
        # Contrast: MSFT alert is at .000000000Z so .000000005Z IS 5 ns post-alert and stops out.
        ForwardPriceSnapshot(
            symbol="MSFT",
            eval_ts_utc=cast(datetime, pre_alert_5ns_iso),
            price=Decimal("95.00"),
        ),
        ForwardPriceSnapshot(
            symbol="MSFT",
            eval_ts_utc=gen_dt,
            price=Decimal("102.00"),
        ),
    ]
    m_repro = build_post_alert_performance_manifest(
        alerts=[alert_from_iso, alert_from_dt_ns, default_alert],
        forward_snapshots=snaps_repro,
        min_horizon_sec=60,
        generated_at_utc=gen_dt,
    )
    by_id = {r["alert_id"]: r for r in m_repro["records"]}
    for aid in ("r7-p1c-iso", "r7-p1c-dtns"):
        rec = by_id[aid]
        assert rec["alert_ts_utc"] == "2026-12-16T15:58:00.000000009+00:00"
        assert rec["lookahead_rejected_bars_count"] == 1
        assert rec["causal_rejected_bars_count"] == 1
        assert rec["stopped_out"] is False
        assert rec["stop_exit_ts_utc"] is None
        assert Decimal(rec["realized_exit_price"]) == Decimal("102.0000")
        assert rec["classification"] == "TRUE_EARLY_META_TREND"

    # Contrast: MSFT (alert at .000000000Z) DOES stop out at .000000005Z.
    assert by_id["r7-default-ns"]["alert_ts_utc"] == "2026-12-16T15:58:00+00:00"
    assert by_id["r7-default-ns"]["stopped_out"] is True
    assert by_id["r7-default-ns"]["stop_exit_ts_utc"] == "2026-12-16T15:58:00.000000005+00:00"
    assert Decimal(by_id["r7-default-ns"]["realized_exit_price"]) == Decimal("95.0000")

    # 2) Post-alert +1 ns quote (15:58:00.000000010Z) DOES trigger stop; straddling OHLC bar
    #    opening 4 ns before alert clips to close-only; min-horizon & future-alert enforce ns.
    m_bounds = build_post_alert_performance_manifest(
        alerts=[
            alert_from_iso,
            AlertEventRecord(
                alert_id="r7-straddle",
                symbol="STRAD",
                side="LONG",
                alert_ts_utc=cast(datetime, alert_9ns_iso),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("99.00"),
            ),
            AlertEventRecord(
                alert_id="r7-immature",
                symbol="IMMAT",
                side="LONG",
                alert_ts_utc=cast(datetime, alert_9ns_iso),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("99.00"),
            ),
            AlertEventRecord(
                alert_id="r7-fut-alert",
                symbol="FUTA",
                side="LONG",
                alert_ts_utc=cast(datetime, "2026-12-16T16:00:00.000000001Z"),
                entry_price=Decimal("100.00"),
                stop_price=Decimal("99.00"),
            ),
        ],
        forward_snapshots=[
            ForwardPriceSnapshot(
                symbol="NVDA",
                eval_ts_utc=cast(datetime, post_alert_10ns_iso),
                price=Decimal("95.00"),
            ),
            ForwardPriceSnapshot(
                symbol="NVDA",
                eval_ts_utc=gen_dt,
                price=Decimal("102.00"),
            ),
            # Bar opens 4 ns before alert -> straddling -> low=95 must be clipped to close=102.
            ForwardPriceSnapshot(
                symbol="STRAD",
                eval_ts_utc=gen_dt,
                bar_open_ts_utc=cast(datetime, pre_alert_5ns_iso),
                open=Decimal("100.00"),
                high=Decimal("103.00"),
                low=Decimal("95.00"),
                price=Decimal("102.00"),
            ),
            # 59.999999996s elapsed (< 60s min_horizon_sec) -> immature!
            ForwardPriceSnapshot(
                symbol="IMMAT",
                eval_ts_utc=cast(datetime, "2026-12-16T15:59:00.000000005Z"),
                price=Decimal("102.00"),
            ),
        ],
        min_horizon_sec=60,
        generated_at_utc=gen_dt,
    )
    by_b = {r["alert_id"]: r for r in m_bounds["records"]}
    assert by_b["r7-p1c-iso"]["stopped_out"] is True
    assert by_b["r7-p1c-iso"]["stop_exit_ts_utc"] == "2026-12-16T15:58:00.000000010+00:00"
    assert by_b["r7-straddle"]["straddling_bars_clipped_count"] == 1
    assert by_b["r7-straddle"]["stopped_out"] is False
    assert Decimal(by_b["r7-straddle"]["realized_exit_price"]) == Decimal("102.0000")
    assert by_b["r7-immature"]["pending_reason"] == "IMMATURE_HORIZON_BELOW_MIN_SEC"
    assert by_b["r7-fut-alert"]["causal_rejected"] is True
    assert by_b["r7-fut-alert"]["pending_reason"] == "FUTURE_ALERT_TIMESTAMP_AFTER_GENERATED_AT"

    # 3) All 4 alert loaders (staged JSON, Parquet archive Datetime('ns','UTC'), grand rank, cloud)
    #    preserve exact alert_ts_ns and block the pre-alert 15:58:00.000000005Z quote at 95.
    mdir = tmp_path / "p1c_all_loaders"
    pdir = mdir / "tv_sota_pack"
    pdir.mkdir(parents=True)
    (pdir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "ldr-staged",
                        "symbol": "STG1",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": alert_9ns_iso,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pl.DataFrame(
        {
            "alert_id": ["ldr-parquet"],
            "symbol": ["PRQ1"],
            "side": ["BUY"],
            "session": ["REGULAR"],
            "trigger_price": [100.0],
            "stop_price": [99.0],
            "staged_at_utc": pl.Series([alert_base_ns + 9], dtype=pl.Datetime("ns", "UTC")),
        }
    ).write_parquet(pdir / "tv_staged_presets.parquet")
    (pdir / "tv_grand_rank_alerts.json").write_text(
        json.dumps(
            {
                # Outer generated_at_utc is +1 ns AFTER alert -> MUST NOT be treated as causal!
                "generated_at_utc": post_alert_10ns_iso,
                "active_session": "LEAKED_SESSION",
                "alerts": [
                    {
                        "symbol": "GRK1",
                        "stage": "PARABOLIC_CLIMAX_SURGE",
                        "payload": {
                            "alert_id": "ldr-grandrank",
                            "symbol": "GRK1",
                            "side": "BUY",
                            "trigger_price": 100.0,
                            "stop_price": 99.0,
                            "staged_at_utc": alert_9ns_iso,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (pdir / "tv_cloud_alerts_live_cache.json").write_text(
        json.dumps(
            {
                "recent_alert_log_events": [
                    {
                        "alert_id": "ldr-cloud",
                        "symbol": "CLD1",
                        "side": "BUY",
                        "entry_price": 100.0,
                        "stop_price": 99.0,
                        "fired_at": "2026-12-16T15:58:00.000000009+00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    snaps_jsonl = tmp_path / "p1c_snaps.jsonl"
    snaps_jsonl.write_text(
        "".join(
            json.dumps(row) + "\n"
            for sym in ("STG1", "PRQ1", "GRK1", "CLD1")
            for row in (
                {"symbol": sym, "eval_ts_utc": pre_alert_5ns_iso, "price": "95.00"},
                {"symbol": sym, "eval_ts_ns": gen_ns, "price": "102.00"},
            )
        ),
        encoding="utf-8",
    )
    m_ldr = run_monitor_from_manifest_dir(
        manifest_dir=mdir,
        forward_snapshots_path=snaps_jsonl,
        min_horizon_sec=60,
        generated_at_utc=gen_dt,
    )
    assert m_ldr["usable_denominator"] == 4
    by_ldr = {r["alert_id"]: r for r in m_ldr["records"]}
    for aid in ("ldr-staged", "ldr-parquet", "ldr-grandrank", "ldr-cloud"):
        rec = by_ldr[aid]
        assert rec["alert_ts_utc"] == "2026-12-16T15:58:00.000000009+00:00"
        assert rec["lookahead_rejected_bars_count"] == 1
        assert rec["stopped_out"] is False
        assert rec["stop_exit_ts_utc"] is None
        assert Decimal(rec["realized_exit_price"]) == Decimal("102.0000")
    # Grand-rank outer wrapper at +1 ns post-alert was rejected as non-causal.
    assert by_ldr["ldr-grandrank"]["session"] is None
    assert by_ldr["ldr-grandrank"]["stage"] is None

    # 4) AlertEventRecord rejects inconsistent / bool alert_ts_ns; duplicate merge preserves ns.
    with pytest.raises(CausalGuardViolationError):
        AlertEventRecord(
            alert_id="bad-ns",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=alert_base_dt,
            alert_ts_ns=alert_base_ns + 1_000,
            entry_price=Decimal("100.00"),
            stop_price=Decimal("99.00"),
        )
    with pytest.raises(CausalGuardViolationError):
        AlertEventRecord(
            alert_id="bad-bool-ns",
            symbol="NVDA",
            side="LONG",
            alert_ts_utc=alert_base_dt,
            alert_ts_ns=cast(int, False),
            entry_price=Decimal("100.00"),
            stop_price=Decimal("99.00"),
        )
    dup_primary = AlertEventRecord(
        alert_id="dup-ns",
        symbol="NVDA",
        side="LONG",
        alert_ts_utc=alert_base_dt,
        alert_ts_ns=alert_base_ns + 9,
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
    )
    dup_incoming = AlertEventRecord(
        alert_id="dup-ns",
        symbol="NVDA",
        side="LONG",
        alert_ts_utc=alert_base_dt,
        alert_ts_ns=alert_base_ns + 9,
        entry_price=Decimal("100.00"),
        stop_price=Decimal("99.00"),
        stage="EARLY_STAGE_IGNITION",
    )
    merged_dup, _ = pam._merge_duplicate_alert(dup_primary, dup_incoming)
    assert merged_dup.alert_ts_ns == alert_base_ns + 9
    assert merged_dup.stage == "EARLY_STAGE_IGNITION"


def test_w7_r7_p2_b_manifest_generated_at_utc_preserves_exact_ns(tmp_path: Path) -> None:
    """W7 R7 P2-B: Manifest generated_at_utc preserves exact ns matching eval_ts_utc."""
    gen_base = FIXED_GENERATED_AT  # 2026-12-16T16:00:00+00:00
    gen_ns_1 = pam._dt_to_epoch_ns(gen_base) + 1
    expected_iso = "2026-12-16T16:00:00.000000001+00:00"

    alert = _alert(
        alert_id="p2b-alert",
        symbol="NVDA",
        alert_ts_utc=datetime(2026, 12, 16, 15, 58, 0, tzinfo=UTC),
    )
    snaps = [
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=gen_base,
            eval_ts_ns=gen_ns_1,
            price=Decimal("103.00"),
        ),
        # +1 ns after generated_at_ns -> MUST be rejected as future!
        ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=gen_base,
            eval_ts_ns=gen_ns_1 + 1,
            price=Decimal("199.00"),
        ),
    ]

    variants: tuple[tuple[str, dict[str, Any]], ...] = (
        ("iso_z", {"generated_at_utc": "2026-12-16T16:00:00.000000001Z"}),
        ("iso_hour_offset", {"generated_at_utc": "2026-12-16T16:00:00.000000001+00"}),
        ("int_ns", {"generated_at_utc": gen_ns_1}),
        ("dt_and_ns", {"generated_at_utc": gen_base, "generated_at_ns": gen_ns_1}),
        ("ns_only", {"generated_at_utc": None, "generated_at_ns": gen_ns_1}),
    )
    for label, gen_kwargs in variants:
        manifest = build_post_alert_performance_manifest(
            alerts=[alert],
            forward_snapshots=snaps,
            min_horizon_sec=60,
            **gen_kwargs,
        )
        assert manifest["generated_at_utc"] == expected_iso, label
        assert manifest["usable_denominator"] == 1, label
        rec = manifest["records"][0]
        assert rec["eval_ts_utc"] == expected_iso, label
        assert manifest["generated_at_utc"] == rec["eval_ts_utc"], label
        assert rec["future_clock_rejected_bars_count"] == 1, label
        assert Decimal(rec["eval_price"]) == Decimal("103.0000"), label
        assert verify_manifest_sha256(manifest) is True, label

    # CLI --generated-at-utc with sub-us ns also emits matching generated_at_utc & eval_ts_utc.
    mdir = tmp_path / "p2b_cli_dir"
    pdir = mdir / "tv_sota_pack"
    pdir.mkdir(parents=True)
    (pdir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "p2b-cli",
                        "symbol": "NVDA",
                        "side": "BUY",
                        "trigger_price": 100.0,
                        "stop_price": 99.0,
                        "staged_at_utc": "2026-12-16T15:58:00Z",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    fwd_jsonl = tmp_path / "p2b_cli_snaps.jsonl"
    fwd_jsonl.write_text(
        json.dumps(
            {"symbol": "NVDA", "eval_ts_utc": "2026-12-16T16:00:00.000000001Z", "price": "103.00"}
        )
        + "\n"
        + json.dumps(
            {"symbol": "NVDA", "eval_ts_utc": "2026-12-16T16:00:00.000000002Z", "price": "199.00"}
        )
        + "\n",
        encoding="utf-8",
    )
    out_manifest = tmp_path / "p2b_cli_out.json"
    rc = main(
        [
            "--manifest-dir",
            str(mdir),
            "--forward-snapshots",
            str(fwd_jsonl),
            "--generated-at-utc",
            "2026-12-16T16:00:00.000000001Z",
            "--out",
            str(out_manifest),
        ]
    )
    assert rc == 0
    cli_manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert cli_manifest["generated_at_utc"] == expected_iso
    assert cli_manifest["records"][0]["eval_ts_utc"] == expected_iso
    assert cli_manifest["records"][0]["future_clock_rejected_bars_count"] == 1
    assert verify_manifest_sha256(cli_manifest) is True

    # Fail-closed validation on disagreeing generated_at_ns, bool, or week-date.
    with pytest.raises(CausalGuardViolationError):
        build_post_alert_performance_manifest(
            alerts=[alert],
            forward_snapshots=snaps,
            generated_at_utc="2026-12-16T16:00:00.000000001Z",
            generated_at_ns=gen_ns_1 + 1,
        )
    with pytest.raises(CausalGuardViolationError):
        build_post_alert_performance_manifest(
            alerts=[alert],
            forward_snapshots=snaps,
            generated_at_utc=None,
            generated_at_ns=cast(int, False),
        )
    with pytest.raises(CausalGuardViolationError):
        build_post_alert_performance_manifest(
            alerts=[alert],
            forward_snapshots=snaps,
            generated_at_utc="2026-W51-3T16:00:00.000000001Z",
        )


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R8 post-alert regressions (P1-02 conflicting ts, P2-03 ms)
# ---------------------------------------------------------------------------


def test_w7_r8_p1_02_conflicting_staged_and_alert_ts_ns_rejected_fail_closed(
    tmp_path: Path,
) -> None:
    """R8 P1-02: Conflicting staged_at_ns vs alert_ts_ns MUST be rejected (no pre-alert stop)."""
    base_ns = 1_790_870_280_000_000_000  # 2026-10-01T15:58:00Z
    staged_path = tmp_path / "staged_tv_presets.json"
    staged_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "conflict_ns_1",
                        "symbol": "CONF",
                        "side": "LONG",
                        "staged_at_ns": base_ns,
                        "alert_ts_ns": base_ns + 9,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    },
                    {
                        "alert_id": "agree_ns_1",
                        "symbol": "AGRE",
                        "side": "LONG",
                        "staged_at_ns": base_ns + 9,
                        "alert_ts_ns": base_ns + 9,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    alerts, meta = pam._ingest_staged_presets_json(staged_path, {})
    assert [a.alert_id for a in alerts] == ["agree_ns_1"]
    assert alerts[0].alert_ts_ns == base_ns + 9
    assert meta["skipped_reasons"].get("invalid_timestamp") == 1


def test_w7_r8_p2_03_epoch_millisecond_quote_and_ts_utc_ms_supported(tmp_path: Path) -> None:
    """R8 P2-03: Epoch-ms `quote_ts_utc` and `ts_utc_ms` parse cleanly and cross-check agreement."""
    quote_ms = 1_790_870_400_000  # 2026-10-01T16:00:00Z
    alert_ms = 1_790_870_280_000  # 2026-10-01T15:58:00Z
    dt_q, ns_q = pam._parse_exact_utc_dt_and_ns(
        quote_ms, field_name="movers.row_quote_ts_utc", allow_epoch_ms=True
    )
    assert ns_q == quote_ms * 1_000_000
    assert dt_q == datetime(2026, 10, 1, 16, 0, 0, tzinfo=UTC)

    # Disagreement between epoch-ms and explicit_ns still fails closed
    with pytest.raises(pam.CausalGuardViolationError, match="disagrees"):
        pam._parse_exact_utc_dt_and_ns(
            quote_ms,
            field_name="movers.row_quote_ts_utc",
            explicit_ns=quote_ms * 1_000_000 + 1,
            allow_epoch_ms=True,
        )

    # Staged preset with ts_utc_ms only AND ts_utc_ms + agreeing/disagreeing alert_ts_ns
    staged_path = tmp_path / "staged_ms.json"
    staged_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "ms_only",
                        "symbol": "MSOK",
                        "side": "LONG",
                        "ts_utc_ms": alert_ms,
                        "trigger_price": "50.00",
                    },
                    {
                        "alert_id": "ms_agree",
                        "symbol": "MSAG",
                        "side": "LONG",
                        "ts_utc_ms": alert_ms,
                        "alert_ts_ns": alert_ms * 1_000_000,
                        "trigger_price": "50.00",
                    },
                    {
                        "alert_id": "ms_conflict",
                        "symbol": "MSCF",
                        "side": "LONG",
                        "ts_utc_ms": alert_ms,
                        "alert_ts_ns": alert_ms * 1_000_000 + 5,
                        "trigger_price": "50.00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    alerts, meta = pam._ingest_staged_presets_json(staged_path, {})
    assert [a.alert_id for a in alerts] == ["ms_only", "ms_agree"]
    assert all(a.alert_ts_ns == alert_ms * 1_000_000 for a in alerts)
    assert meta["skipped_reasons"].get("invalid_timestamp") == 1

    # Movers manifest with integer epoch-ms quote_ts_utc parses without quarantining
    movers_path = tmp_path / "movers_ms.json"
    movers_path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-01T16:00:00Z",
                "full_market_top_movers": [
                    {
                        "symbol": "MSOK",
                        "last_price": "51.25",
                        "quote_ts_utc": quote_ms,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ctx_map, snaps, movers_meta = pam._parse_movers_manifest(
        movers_path, grading_mode="FIT_PREWALL"
    )
    assert movers_meta["malformed_rows_quarantined"] == 0
    assert "MSOK" in ctx_map
    assert len(snaps) == 1 and snaps[0].eval_ts_ns == quote_ms * 1_000_000
    assert ctx_map["MSOK"].observations[0].obs_ts_ns == quote_ms * 1_000_000


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R9 post-alert regressions (P1-05 bridge, P1-06 float, P1-07 aliases)
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str = "assertion failed") -> None:
    """Non-removable assertion helper that stays enforced under `python -O`."""
    if not condition:
        raise AssertionError(message)


def test_w7_r9_p1_05_real_bridge_delayed_staging_accepted_while_backdated_rejected(
    tmp_path: Path,
) -> None:
    """R9 P1-05: Real bridge presets (`ts_utc_ms` <= `staged_at_utc`) pass; backdating rejects."""
    bar_close_ms = 1_790_870_280_000  # 2026-10-01T15:58:00Z
    bar_close_ns = bar_close_ms * 1_000_000
    delayed_staged_iso = "2026-10-01T15:58:02.250000+00:00"
    delayed_staged_ns = bar_close_ns + 2_250_000_000
    backdated_staged_iso = "2026-10-01T15:57:59.999999+00:00"

    staged_path = tmp_path / "r9_bridge_presets.json"
    staged_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "bridge_delayed_ok",
                        "symbol": "BRDG",
                        "side": "BUY",
                        "ts_utc_ms": bar_close_ms,
                        "staged_at_utc": delayed_staged_iso,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    },
                    {
                        "alert_id": "bridge_backdated_bad",
                        "symbol": "BACK",
                        "side": "BUY",
                        "ts_utc_ms": bar_close_ms,
                        "staged_at_utc": backdated_staged_iso,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    },
                    {
                        "alert_id": "group_a_disagree_bad",
                        "symbol": "GRPA",
                        "side": "BUY",
                        "ts_utc_ms": bar_close_ms,
                        "alert_ts_ns": bar_close_ns + 1,
                        "staged_at_utc": delayed_staged_iso,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    },
                    {
                        "alert_id": "group_b_disagree_bad",
                        "symbol": "GRPB",
                        "side": "BUY",
                        "ts_utc_ms": bar_close_ms,
                        "staged_at_utc": delayed_staged_iso,
                        "staged_at_ns": delayed_staged_ns + 1,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    alerts, meta = pam._ingest_staged_presets_json(staged_path, {})
    _require([a.alert_id for a in alerts] == ["bridge_delayed_ok"], f"alerts={alerts}")
    _require(alerts[0].alert_ts_ns == delayed_staged_ns, f"ns={alerts[0].alert_ts_ns}")
    _require(meta["skipped_reasons"].get("invalid_timestamp") == 3, f"meta={meta}")

    # Grand-rank embedded real bridge preset with delayed staging also passes cleanly
    gr_path = tmp_path / "r9_grand_rank.json"
    gr_path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-01T16:00:00Z",
                "alerts": [
                    {
                        "symbol": "BRDG",
                        "payload": {
                            "alert_id": "gr_bridge_delayed_ok",
                            "symbol": "BRDG",
                            "side": "BUY",
                            "ts_utc_ms": bar_close_ms,
                            "staged_at_utc": delayed_staged_iso,
                            "trigger_price": "100.00",
                            "stop_price": "98.00",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    gr_alerts, gr_meta = pam._ingest_grand_rank_alerts(gr_path, {})
    _require([a.alert_id for a in gr_alerts] == ["gr_bridge_delayed_ok"], f"gr={gr_alerts}")
    _require(gr_alerts[0].alert_ts_ns == delayed_staged_ns, f"gr_ns={gr_alerts[0].alert_ts_ns}")
    _require(gr_meta["skipped_malformed_rows"] == 0, f"gr_meta={gr_meta}")


def test_w7_r9_p1_06_float_timestamps_rejected_fail_closed(tmp_path: Path) -> None:
    """R9 P1-06: Float timestamps (e.g. 1797436680.0000002) MUST fail closed everywhere."""
    bad_float = 1797436680.0000002
    with pytest.raises(pam.CausalGuardViolationError, match="float"):
        pam._parse_utc_dt(cast(Any, bad_float), field_name="probe")
    with pytest.raises(pam.CausalGuardViolationError, match="float"):
        pam._parse_utc_dt_and_ns(bad_float, field_name="probe")
    with pytest.raises(pam.CausalGuardViolationError, match="float"):
        pam._parse_exact_utc_dt_and_ns(bad_float, field_name="probe", allow_epoch_ms=True)

    staged_path = tmp_path / "r9_float_staged.json"
    staged_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "float_staged",
                        "symbol": "FLT1",
                        "side": "LONG",
                        "staged_at_utc": bad_float,
                        "trigger_price": "50.00",
                    },
                    {
                        "alert_id": "float_alert_utc",
                        "symbol": "FLT2",
                        "side": "LONG",
                        "alert_ts_utc": bad_float,
                        "trigger_price": "50.00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    alerts, meta = pam._ingest_staged_presets_json(staged_path, {})
    _require(alerts == [], f"expected no alerts, got {alerts}")
    _require(meta["skipped_reasons"].get("invalid_timestamp") == 2, f"meta={meta}")

    fwd_path = tmp_path / "r9_float_fwd.jsonl"
    fwd_path.write_text(
        json.dumps({"symbol": "FLT1", "eval_ts_utc": bad_float, "price": "51.00"}) + "\n",
        encoding="utf-8",
    )
    snaps, fmeta = pam._load_forward_snapshots_with_meta(fwd_path)
    _require(snaps == [], f"expected no snaps, got {snaps}")
    _require(fmeta["skipped_malformed_rows"] == 1, f"fmeta={fmeta}")


def test_w7_r9_p1_07_movers_manifest_checks_all_timestamp_aliases(tmp_path: Path) -> None:
    """R9 P1-07: Movers & snapshots check ALL timestamp aliases (no +1 ns future masking)."""
    movers_path = tmp_path / "r9_movers_aliases.json"
    movers_path.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-01T16:00:00Z",
                "full_market_top_movers": [
                    {
                        "symbol": "FUTURE1NS",
                        "last_price": "101.00",
                        "quote_ts_utc": "2026-10-01T15:58:00Z",
                        "price_ts_utc": "2026-10-01T15:58:00.000000001Z",
                    },
                    {
                        "symbol": "BADALIAS",
                        "last_price": "101.00",
                        "quote_ts_utc": "2026-10-01T15:58:00Z",
                        "price_ts_utc": "not-a-timestamp",
                    },
                    {
                        "symbol": "AGREEOK",
                        "last_price": "102.00",
                        "quote_ts_utc": "2026-10-01T15:58:00Z",
                        "price_ts_utc": "2026-10-01T15:58:00+00:00",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ctx_map, snaps, meta = pam._parse_movers_manifest(movers_path, grading_mode="FIT_PREWALL")
    _require(meta["malformed_rows_quarantined"] == 2, f"meta={meta}")
    _require(list(ctx_map.keys()) == ["AGREEOK"], f"ctx={list(ctx_map.keys())}")
    _require([s.symbol for s in snaps] == ["AGREEOK"], f"snaps={snaps}")

    # Sealed-holdout alias MUST raise temporal wall violation (never masked as quarantine!)
    holdout_movers = tmp_path / "r9_movers_holdout_alias.json"
    holdout_movers.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-01T16:00:00Z",
                "full_market_top_movers": [
                    {
                        "symbol": "LEAKH",
                        "last_price": "101.00",
                        "quote_ts_utc": "2026-10-01T15:58:00Z",
                        "price_ts_utc": "2026-10-02T00:00:00.000000001Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(pam.HoldoutLeakageError):
        pam._parse_movers_manifest(holdout_movers, grading_mode="FIT_PREWALL")

    # Forward snapshots also reject disagreeing eval_ts_utc vs bar_close_utc aliases
    fwd_alias = tmp_path / "r9_fwd_alias.jsonl"
    fwd_alias.write_text(
        json.dumps(
            {
                "symbol": "ALSN",
                "eval_ts_utc": "2026-10-01T15:58:00Z",
                "bar_close_utc": "2026-10-01T15:58:00.000000001Z",
                "price": "105.00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    fwd_snaps, fwd_meta = pam._load_forward_snapshots_with_meta(fwd_alias)
    _require(fwd_snaps == [], f"fwd_snaps={fwd_snaps}")
    _require(fwd_meta["skipped_malformed_rows"] == 1, f"fwd_meta={fwd_meta}")


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R10 post-alert regressions (P1-04/05, P2-02/03 -O safe)
# ---------------------------------------------------------------------------


def test_w7_r10_p1_04_delayed_staging_crossing_oct15_et_holdout_never_hides_signal(
    tmp_path: Path,
) -> None:
    """R10 P1-04: Oct 15 23:59:59 ET signal staged Oct 16 00:00:01 ET MUST trip holdout guard."""
    # 2026-10-15T23:59:59-04:00 == 2026-10-16T03:59:59Z (Oct 15 ET -> INSIDE SEALED HOLDOUT!)
    sig_dt = datetime(2026, 10, 16, 3, 59, 59, tzinfo=UTC)
    sig_ms = int(sig_dt.timestamp() * 1000)
    # 2026-10-16T00:00:01-04:00 == 2026-10-16T04:00:01Z (Oct 16 ET & UTC -> outside holdout!)
    stg_iso = "2026-10-16T04:00:01+00:00"

    mdir = tmp_path / "r10_p104_mdir"
    mdir.mkdir()
    (mdir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "cross_holdout_midnight",
                        "symbol": "HMDN",
                        "side": "BUY",
                        "ts_utc_ms": sig_ms,
                        "staged_at_utc": stg_iso,
                        "trigger_price": "100.00",
                        "stop_price": "98.00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # (a) strict_holdout_raise=True (default) MUST raise HoldoutLeakageError!
    with pytest.raises(pam.HoldoutLeakageError):
        run_monitor_from_manifest_dir(
            manifest_dir=mdir,
            grading_mode="LIVE_RECORD_SHADOW",
            strict_holdout_raise=True,
            generated_at_utc="2026-10-16T15:00:00Z",
        )

    # (b) LIVE_RECORD_SHADOW with strict_holdout_raise=False MUST redact & contaminate optuna!
    shadow = run_monitor_from_manifest_dir(
        manifest_dir=mdir,
        grading_mode="LIVE_RECORD_SHADOW",
        strict_holdout_raise=False,
        generated_at_utc="2026-10-16T15:00:00Z",
    )
    _require(shadow["holdout_rows_opened"] == 0, f"holdout opened: {shadow['holdout_rows_opened']}")
    _require(
        shadow["compounding_tuning_signals"]["holdout_contaminated"] is True,
        f"expected holdout_contaminated=True: {shadow['compounding_tuning_signals']}",
    )
    _require(
        shadow["compounding_tuning_signals"]["optuna_ready"] is False,
        f"expected optuna_ready=False: {shadow['compounding_tuning_signals']}",
    )
    _require(
        shadow["records"][0]["pending_reason"] == "SEALED_HOLDOUT_WINDOW_REJECTED",
        f"expected redacted holdout record: {shadow['records'][0]}",
    )


def test_w7_r10_p1_05_malformed_or_disagreeing_sibling_never_swallows_holdout_leakage(
    tmp_path: Path,
) -> None:
    """R10 P1-05: Bad/disagreeing sibling alias MUST NOT quarantine away HoldoutLeakageError."""
    # (a) Movers row: malformed quote_ts_utc + sealed-holdout price_ts_utc under FIT_PREWALL
    movers_bad_sibling = tmp_path / "r10_movers_bad_sib.json"
    movers_bad_sibling.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-10-01T16:00:00Z",
                "full_market_top_movers": [
                    {
                        "symbol": "MSIB",
                        "last_price": "101.00",
                        "quote_ts_utc": "not-a-timestamp",
                        "price_ts_utc": "2026-10-05T15:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(pam.HoldoutLeakageError):
        pam._parse_movers_manifest(movers_bad_sibling, grading_mode="FIT_PREWALL")

    # (b) Forward snapshot JSONL: disagreeing pre-wall + sealed-holdout aliases under FIT_PREWALL
    mdir_fwd = tmp_path / "r10_fwd_disagree"
    mdir_fwd.mkdir()
    (mdir_fwd / "forward_snapshots.jsonl").write_text(
        json.dumps(
            {
                "symbol": "FSIB",
                "eval_ts_utc": "2026-10-01T15:00:00Z",
                "bar_close_utc": "2026-10-05T15:00:00Z",
                "price": "102.00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(pam.HoldoutLeakageError):
        run_monitor_from_manifest_dir(
            manifest_dir=mdir_fwd,
            grading_mode="FIT_PREWALL",
            generated_at_utc="2026-10-01T16:00:00Z",
        )

    # (c) Forward snapshot JSONL: malformed eval_ts_utc + sealed-holdout bar_close_utc
    mdir_fwd_bad = tmp_path / "r10_fwd_bad_sib"
    mdir_fwd_bad.mkdir()
    (mdir_fwd_bad / "forward_snapshots.jsonl").write_text(
        json.dumps(
            {
                "symbol": "FSIB2",
                "eval_ts_utc": "bad-ts",
                "bar_close_utc": "2026-10-05T15:00:00Z",
                "price": "102.00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(pam.HoldoutLeakageError):
        run_monitor_from_manifest_dir(
            manifest_dir=mdir_fwd_bad,
            grading_mode="FIT_PREWALL",
            generated_at_utc="2026-10-01T16:00:00Z",
        )
    # In LIVE_RECORD_SHADOW (strict_holdout_raise=False), skipped row still taints optuna_ready!
    shadow_fwd = run_monitor_from_manifest_dir(
        manifest_dir=mdir_fwd_bad,
        grading_mode="LIVE_RECORD_SHADOW",
        strict_holdout_raise=False,
        generated_at_utc="2026-12-16T16:00:00Z",
    )
    _require(
        shadow_fwd["compounding_tuning_signals"]["holdout_contaminated"] is True,
        f"skipped holdout snapshot failed to taint shadow manifest: {shadow_fwd}",
    )
    _require(
        shadow_fwd["compounding_tuning_signals"]["optuna_ready"] is False,
        f"optuna_ready leaked: {shadow_fwd}",
    )

    # (d) Staged preset with malformed staged_at_utc + sealed-holdout alert_ts_utc under FIT_PREWALL
    mdir_stg = tmp_path / "r10_stg_bad_sib"
    mdir_stg.mkdir()
    (mdir_stg / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "bad_sib_holdout",
                        "symbol": "SSIB",
                        "side": "BUY",
                        "staged_at_utc": "not-a-timestamp",
                        "alert_ts_utc": "2026-10-05T15:00:00Z",
                        "trigger_price": "50.00",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(pam.HoldoutLeakageError):
        run_monitor_from_manifest_dir(
            manifest_dir=mdir_stg,
            grading_mode="FIT_PREWALL",
            generated_at_utc="2026-10-01T16:00:00Z",
        )


def test_w7_r10_p2_02_integer_epoch_seconds_alert_ts_accepted_while_floats_rejected(
    tmp_path: Path,
) -> None:
    """R10 P2-02: Integer epoch seconds on `alert_ts_utc` pass; floats and 16-digit us fail."""
    sec_epoch = 1_790_870_280  # 2026-10-01T15:58:00Z
    staged_path = tmp_path / "r10_epoch_sec.json"
    staged_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "alert_id": "int_sec_ok",
                        "symbol": "SECO",
                        "side": "LONG",
                        "alert_ts_utc": sec_epoch,
                        "trigger_price": "80.00",
                    },
                    {
                        "alert_id": "float_sec_bad",
                        "symbol": "SECF",
                        "side": "LONG",
                        "alert_ts_utc": 1790870280.0000002,
                        "trigger_price": "80.00",
                    },
                    {
                        "alert_id": "us_int_bad",
                        "symbol": "SECU",
                        "side": "LONG",
                        "alert_ts_utc": sec_epoch * 1_000_000,
                        "trigger_price": "80.00",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    alerts, meta = pam._ingest_staged_presets_json(staged_path, {})
    _require([a.alert_id for a in alerts] == ["int_sec_ok"], f"alerts={alerts}")
    _require(alerts[0].alert_ts_ns == sec_epoch * 1_000_000_000, f"ns={alerts[0].alert_ts_ns}")
    _require(meta["skipped_reasons"].get("invalid_timestamp") == 2, f"meta={meta}")
