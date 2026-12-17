"""Offline unit & synthetic SIM replay tests for PR-T3 sub-second ignition & post-alert grader."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from tier0_sota import risk as risk_kernel
from tier0_sota.tv import post_alert_grader as grader
from tier0_sota.tv import subsecond_ignition as subsec

_NS = 1_000_000_000


def _utc_ns(iso: str) -> int:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(UTC)
    return int(dt.timestamp() * _NS)


def _make_buy_burst(
    base_ns: int,
    *,
    base_price: float = 100.0,
    n_trades: int = 8,
    size: float = 500.0,
    spread: float = 0.04,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    quotes = []
    trades = []
    for i in range(n_trades):
        q_ts = base_ns + i * 500_000_000
        t_ts = q_ts + 200_000_000
        bid = base_price + i * 0.01
        ask = bid + spread
        quotes.append(
            {
                "ts_ns": q_ts,
                "bid": bid,
                "ask": ask,
                "bid_size": 1000.0 + i * 250.0,
                "ask_size": max(100.0, 500.0 - i * 40.0),
            }
        )
        trades.append(
            {
                "ts_ns": t_ts,
                "price": ask,
                "size": size,
            }
        )
    return pl.DataFrame(trades), pl.DataFrame(quotes)


def test_lee_ready_strict_pit_and_bad_quote_rejection() -> None:
    """Lee-Ready enforces strict quote_ts < trade_ts and rejects locked/crossed/stale books."""
    t0 = _utc_ns("2026-09-25T14:00:00Z")
    quotes = pl.DataFrame(
        [
            {"ts_ns": t0, "bid": 100.00, "ask": 100.04, "bid_size": 500.0, "ask_size": 500.0},
            # Locked quote at t0 + 1s (must be rejected)
            {
                "ts_ns": t0 + 1 * _NS,
                "bid": 100.05,
                "ask": 100.05,
                "bid_size": 500.0,
                "ask_size": 500.0,
            },
            # Crossed quote at t0 + 2s (must be rejected)
            {
                "ts_ns": t0 + 2 * _NS,
                "bid": 100.10,
                "ask": 100.08,
                "bid_size": 500.0,
                "ask_size": 500.0,
            },
            # Valid quote at t0 + 3s
            {
                "ts_ns": t0 + 3 * _NS,
                "bid": 100.10,
                "ask": 100.14,
                "bid_size": 600.0,
                "ask_size": 400.0,
            },
        ]
    )
    trades = pl.DataFrame(
        [
            # Simultaneous with quote[0] -> strictly NO prior quote (quote_ts < trade_ts fails!)
            {"ts_ns": t0, "price": 100.04, "size": 100.0},
            # Valid buy above midpoint of quote[0]
            {"ts_ns": t0 + 500_000_000, "price": 100.04, "size": 100.0},
            # Trade after locked quote[1] -> rejected
            {"ts_ns": t0 + 1_500_000_000, "price": 100.05, "size": 100.0},
            # Trade after crossed quote[2] -> rejected
            {"ts_ns": t0 + 2_500_000_000, "price": 100.09, "size": 100.0},
            # Midpoint trade after valid quote[3] -> tick-test tiebreak (+1 since 100.12 > 100.09)
            {"ts_ns": t0 + 3_500_000_000, "price": 100.12, "size": 100.0},
            # Stale trade 10s later (> 5s max_quote_age_ns) -> rejected
            {"ts_ns": t0 + 13_500_000_000, "price": 100.14, "size": 100.0},
        ]
    )
    res = subsec.classify_lee_ready_strict_pit(trades, quotes, max_quote_age_ns=5 * _NS)
    assert res["quote_valid"].to_list() == [False, True, False, False, True, False]
    assert res["aggressor_sign"].to_list() == [0, 1, 0, 0, 1, 0]


def test_subsecond_ignition_track_split_chase_reject_nonblocking_mtf_and_rank_parity() -> None:
    """Verify Track 1/2 split, POST_INCENTIVE_CHASE_REJECT, MTF non-blocking, and <1e-9 parity."""
    t0 = _utc_ns("2026-09-25T14:00:00Z")
    as_of = t0 + 4 * _NS

    # 1. Track 1 early meta-trend (NVDA) — test with aligned vs divergent MTF
    t_nvda, q_nvda = _make_buy_burst(t0, base_price=140.0, n_trades=8, size=600.0, spread=0.04)
    snap_aligned = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
        daily_change_pct=3.2,
        vwap_z=0.9,
        mtf_direction=1,
    )
    snap_divergent = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
        daily_change_pct=3.2,
        vwap_z=0.9,
        mtf_direction=-1,
    )
    assert snap_aligned.track == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert snap_aligned.ignition_fired is True
    assert snap_aligned.signal_side == "LONG"
    assert snap_aligned.chase_status == "EARLY_IGNITION_PASS"
    assert snap_aligned.mtf_agreement == "MTF_ALIGNED"
    assert snap_aligned.delays_ignition is False
    assert snap_aligned.order_eligible is False
    assert snap_aligned.paper_only is True
    assert snap_aligned.live_execution_enabled is False
    assert snap_aligned.semi_auto_confirmed is False
    assert snap_aligned.max_buy_sweep_streak >= 6
    assert snap_aligned.ofi_norm_5s > 0.25
    assert 0.0 < snap_aligned.vpin <= 1.0

    # Critical invariant: MTF divergence NEVER blocks or delays ignition!
    assert snap_divergent.ignition_fired is True
    assert snap_divergent.signal_side == "LONG"
    assert snap_divergent.chase_status == "EARLY_IGNITION_PASS"
    assert snap_divergent.mtf_agreement == "MTF_DIVERGENT_NONBLOCK"
    assert snap_divergent.delays_ignition is False

    # 2. Track 2 small-cap early extreme mover (SMCP)
    t_smcp, q_smcp = _make_buy_burst(t0, base_price=4.50, n_trades=8, size=3000.0, spread=0.02)
    snap_t2 = subsec.evaluate_subsecond_ignition(
        symbol="SMCP",
        trades=t_smcp,
        quotes=q_smcp,
        as_of_ns=as_of,
        baseline_5s_volume=3000.0,
        session_dollar_vol=6_000_000.0,
        daily_change_pct=8.5,
        vwap_z=1.1,
        mtf_direction=None,
    )
    assert snap_t2.track == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert snap_t2.ignition_fired is True
    assert snap_t2.chase_status == "EARLY_IGNITION_PASS"
    assert snap_t2.mtf_agreement == "OPTIONAL_UNAVAILABLE"

    # 3. Extended post-incentive chase candidate -> POST_INCENTIVE_CHASE_REJECT
    snap_chase = subsec.evaluate_subsecond_ignition(
        symbol="LATE",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=300_000_000.0,
        daily_change_pct=15.4,
        vwap_z=2.8,
    )
    assert snap_chase.ignition_fired is False
    assert snap_chase.signal_side == "NONE"
    assert snap_chase.chase_status == "POST_INCENTIVE_CHASE_REJECT"
    assert snap_chase.chase_reason is not None

    # 4. Cross-sectional Polars vs DuckDB SQL ranking parity (< 1e-9)
    snaps = [snap_aligned, snap_t2, snap_chase]
    pl_rank = subsec.rank_subsecond_ignition_polars(snaps)
    db_rank = subsec.rank_subsecond_ignition_duckdb(snaps)
    assert subsec.compute_rank_parity_max_abs_diff(pl_rank, db_rank) < 1e-9
    # Chase-rejected symbol must be ranked last
    assert pl_rank["symbol"][-1] == "LATE"
    assert pl_rank["order_eligible"].to_list() == [False, False, False]

    # 5. Rule-612 stop preview delegates directly to immutable risk.py
    stop = subsec.estimate_decimal_stop_preview(entry_price=Decimal("140.00"), side="LONG")
    assert stop == risk_kernel.compute_capped_stop_price(Decimal("140.00"), "LONG")


def test_post_alert_grader_asof_horizons_exact_decimal_and_attribution(tmp_path: Path) -> None:
    """Single DuckDB ASOF JOIN grader computes T+5s..T+60m exact Decimal MFE/MAE & attribution."""
    t_alert = _utc_ns("2026-09-25T14:00:00Z")
    alerts = [
        # Alert 1 (Track 1): Clean TRUE_EARLY_META_TREND (+300 bps by T+60m, never hits -200bp stop)
        grader.AlertRecordInput(
            alert_id="a-trend",
            symbol="NVDA",
            track=subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            side="LONG",
            alert_ts_ns=t_alert,
            entry_price=Decimal("100.00"),
            mtf_agreement="MTF_ALIGNED",
        ),
        # Alert 2 (Track 2): POST_INCENTIVE_CHASE_TRAP (crashes through Rule-612 stop immediately)
        grader.AlertRecordInput(
            alert_id="a-trap",
            symbol="SMCP",
            track=subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME,
            side="LONG",
            alert_ts_ns=t_alert,
            entry_price=Decimal("10.00"),
            chase_flagged=True,
        ),
        # Alert 3 (Track 1): FALSE_ALARM_NOISE (flat chop within +/-15 bps)
        grader.AlertRecordInput(
            alert_id="a-noise",
            symbol="MSFT",
            track=subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            side="LONG",
            alert_ts_ns=t_alert,
            entry_price=Decimal("200.00"),
        ),
        # Alert 4 (Track 2): PENDING_OUTCOME (only 30s of forward bars observed < T+5m maturity)
        grader.AlertRecordInput(
            alert_id="a-pending",
            symbol="PEND",
            track=subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME,
            side="LONG",
            alert_ts_ns=t_alert,
            entry_price=Decimal("5.00"),
        ),
    ]

    bar_rows: list[dict[str, object]] = []
    # NVDA steady trend up across all 7 horizons
    nvda_curve = [
        (5, 100.30, 99.90, 100.20),
        (30, 100.70, 100.10, 100.60),
        (60, 101.20, 100.50, 101.00),
        (300, 102.00, 100.90, 101.80),
        (900, 102.80, 101.50, 102.50),
        (1800, 103.50, 102.20, 103.00),
        (3600, 104.00, 102.80, 103.20),
    ]
    for sec, hi, lo, cl in nvda_curve:
        bar_rows.append(
            {"symbol": "NVDA", "ts_ns": t_alert + sec * _NS, "high": hi, "low": lo, "close": cl}
        )

    # SMCP dumps below $9.80 Rule-612 stop at T+30s
    smcp_curve = [
        (5, 10.02, 9.95, 9.96),
        (30, 9.96, 9.72, 9.75),
        (60, 9.80, 9.60, 9.65),
        (300, 9.70, 9.50, 9.55),
    ]
    for sec, hi, lo, cl in smcp_curve:
        bar_rows.append(
            {"symbol": "SMCP", "ts_ns": t_alert + sec * _NS, "high": hi, "low": lo, "close": cl}
        )

    # MSFT flat chop
    for sec in (5, 30, 60, 300, 900):
        bar_rows.append(
            {
                "symbol": "MSFT",
                "ts_ns": t_alert + sec * _NS,
                "high": 200.20,
                "low": 199.80,
                "close": 200.00,
            }
        )

    # PEND only 30s observed -> T+5m is None -> PENDING_OUTCOME
    for sec in (5, 30):
        bar_rows.append(
            {
                "symbol": "PEND",
                "ts_ns": t_alert + sec * _NS,
                "high": 5.05,
                "low": 4.99,
                "close": 5.03,
            }
        )

    manifest = grader.grade_post_alerts_duckdb(
        alerts,
        pl.DataFrame(bar_rows),
        mode="FIT_PREWALL",
    )
    assert manifest.order_eligible is False
    assert manifest.paper_only is True
    assert manifest.live_execution_enabled is False
    assert manifest.semi_auto_confirmed is False

    by_id = {r.alert_id: r for r in manifest.records}

    nvda = by_id["a-trend"]
    assert nvda.classification == "TRUE_EARLY_META_TREND"
    assert nvda.rule612_survived is True
    assert nvda.rule612_stop_price == str(
        risk_kernel.compute_capped_stop_price(Decimal("100.00"), "LONG")
    )
    assert nvda.horizon_returns_bps["T+5s"] == "20.0000"
    assert nvda.horizon_returns_bps["T+30s"] == "60.0000"
    assert nvda.horizon_returns_bps["T+1m"] == "100.0000"
    assert nvda.horizon_returns_bps["T+5m"] == "180.0000"
    assert nvda.horizon_returns_bps["T+60m"] == "320.0000"
    assert nvda.mfe_bps == "400.0000"
    assert nvda.mae_bps == "-10.0000"
    assert nvda.highest_lossless_tier_reached == "T3_2R_LOCK_135R"
    assert nvda.delays_ignition is False

    smcp = by_id["a-trap"]
    assert smcp.classification == "POST_INCENTIVE_CHASE_TRAP"
    assert smcp.rule612_survived is False
    assert smcp.horizon_returns_bps["T+60m"] is None  # not observed -> never fabricated

    msft = by_id["a-noise"]
    assert msft.classification == "FALSE_ALARM_NOISE"

    pend = by_id["a-pending"]
    assert pend.classification == "PENDING_OUTCOME"
    assert pend.horizon_returns_bps["T+30s"] == "60.0000"
    assert pend.horizon_returns_bps["T+5m"] is None

    # Promotion gates fail closed (sample < 30 and sessions < 20)
    t1 = manifest.by_track[subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    t2 = manifest.by_track[subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert t1.usable_denominator == 2
    assert t1.promotion_gate_status == "INSUFFICIENT_SAMPLE"
    assert t2.usable_denominator == 1
    assert t2.promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # Parquet export round-trip
    out_pq = grader.write_post_alert_parquet(manifest, tmp_path / "graded.parquet")
    loaded = pl.read_parquet(out_pq)
    assert loaded.height == 4
    assert loaded["order_eligible"].to_list() == [False, False, False, False]


def test_post_alert_grader_temporal_wall_and_sealed_holdout_refusal() -> None:
    """FIT_PREWALL enforces <= 2026-10-01; BOTH modes unconditionally refuse 2026-10-02..10-15."""
    empty_bars = pl.DataFrame(
        schema={
            "symbol": pl.String,
            "ts_ns": pl.Int64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
        }
    )

    # Sealed holdout alert (2026-10-08) refused in BOTH modes
    holdout_alert = grader.AlertRecordInput(
        alert_id="a-holdout",
        symbol="NVDA",
        track=subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        side="LONG",
        alert_ts_ns=_utc_ns("2026-10-08T14:00:00Z"),
        entry_price=Decimal("100.00"),
    )
    for mode in ("FIT_PREWALL", "LIVE_RECORD_SHADOW"):
        with pytest.raises(grader.HoldoutLeakageError, match="sealed holdout"):
            grader.grade_post_alerts_duckdb([holdout_alert], empty_bars, mode=mode)  # type: ignore[arg-type]

    # Post-holdout live alert refused in FIT_PREWALL, allowed in LIVE_RECORD_SHADOW
    live_alert = grader.AlertRecordInput(
        alert_id="a-live",
        symbol="NVDA",
        track=subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        side="LONG",
        alert_ts_ns=_utc_ns("2026-12-16T14:30:00Z"),
        entry_price=Decimal("140.00"),
    )
    with pytest.raises(grader.HoldoutLeakageError, match="FIT_PREWALL"):
        grader.grade_post_alerts_duckdb([live_alert], empty_bars, mode="FIT_PREWALL")

    live_manifest = grader.grade_post_alerts_duckdb(
        [live_alert], empty_bars, mode="LIVE_RECORD_SHADOW"
    )
    assert len(live_manifest.records) == 1
    assert live_manifest.records[0].classification == "PENDING_OUTCOME"

    # Forward bar leaking into sealed holdout refused even when alert is pre-wall
    prewall_alert = grader.AlertRecordInput(
        alert_id="a-pre",
        symbol="NVDA",
        track=subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        side="LONG",
        alert_ts_ns=_utc_ns("2026-10-01T19:30:00Z"),
        entry_price=Decimal("100.00"),
    )
    leaking_bar = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "ts_ns": _utc_ns("2026-10-02T14:00:00Z"),
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
            }
        ]
    )
    with pytest.raises(grader.HoldoutLeakageError, match="sealed holdout"):
        grader.grade_post_alerts_duckdb([prewall_alert], leaking_bar, mode="FIT_PREWALL")


def test_subsecond_river_adwin_and_skchange_regime_changepoints() -> None:
    """Causal river ADWIN + skchange detect signed order-flow regime shifts strictly <= as_of_ns."""
    t0 = _utc_ns("2026-09-25T14:00:00Z")
    quotes: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []

    # 30 quiet sell-leaning ticks followed by 30 intense buy-sweep ticks -> sharp regime shift
    for i in range(60):
        q_ts = t0 + i * 500_000_000
        t_ts = q_ts + 100_000_000
        bid = 100.00 + (0.0 if i < 30 else (i - 30) * 0.02)
        ask = bid + 0.04
        quotes.append(
            {
                "ts_ns": q_ts,
                "bid": bid,
                "ask": ask,
                "bid_size": 500.0 if i < 30 else 1500.0,
                "ask_size": 1200.0 if i < 30 else 300.0,
            }
        )
        trades.append(
            {
                "ts_ns": t_ts,
                "price": bid if i < 30 else ask,
                "size": 120.0 if i < 30 else 1800.0,
            }
        )

    as_of = t0 + 60 * 500_000_000
    snap = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=pl.DataFrame(trades),
        quotes=pl.DataFrame(quotes),
        as_of_ns=as_of,
        baseline_5s_volume=800.0,
        session_dollar_vol=500_000_000.0,
        daily_change_pct=2.5,
        vwap_z=0.7,
    )
    assert snap.river_adwin_changepoint is True
    assert snap.skchange_regime_break is True
    assert snap.skchange_backend_status == "RAN_SKCHANGE"
    assert snap.skchange_backend_detail is not None
    assert "skchange=" in snap.skchange_backend_detail
    assert snap.ignition_fired is True
    assert snap.delays_ignition is False
    assert snap.order_eligible is False


def test_append_only_duckdb_ledger_and_compounding_tuner_promotion_lock(tmp_path: Path) -> None:
    """Append-only DuckDB/Parquet deduplicates alert_id; tuner stays locked until 30n & 20d."""
    import pandas_market_calendars as mcal

    nyse = mcal.get_calendar("NYSE")
    # 22 valid pre-wall NYSE trading days strictly <= 2026-10-01
    valid_days = [
        ts.date() for ts in nyse.valid_days(start_date="2026-08-25", end_date="2026-10-01")
    ][:22]
    assert len(valid_days) == 22

    alerts: list[grader.AlertRecordInput] = []
    bar_rows: list[dict[str, object]] = []
    for idx in range(30):
        day = valid_days[idx % len(valid_days)]
        t_alert = int(
            datetime(day.year, day.month, day.day, 14, 0, idx, tzinfo=UTC).timestamp() * _NS
        )
        alerts.append(
            grader.AlertRecordInput(
                alert_id=f"a-fit-{idx:02d}",
                symbol="NVDA",
                track=subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                side="LONG",
                alert_ts_ns=t_alert,
                entry_price=Decimal("100.00"),
                mtf_agreement="MTF_ALIGNED",
            )
        )
        for sec, cl in ((5, 100.20), (30, 100.60), (60, 101.00), (300, 101.50)):
            bar_rows.append(
                {
                    "symbol": "NVDA",
                    "ts_ns": t_alert + sec * _NS,
                    "high": cl + 0.15,
                    "low": cl - 0.10,
                    "close": cl,
                }
            )

    bars_df = pl.DataFrame(bar_rows)
    batch1 = grader.grade_post_alerts_duckdb(alerts[:15], bars_df, mode="FIT_PREWALL")
    batch2 = grader.grade_post_alerts_duckdb(alerts[10:], bars_df, mode="FIT_PREWALL")

    # Append-only DuckDB + Parquet deduplication across overlapping batches
    db_path = tmp_path / "post_alert_ledger.duckdb"
    pq_path = tmp_path / "post_alert_ledger.parquet"
    res1 = grader.append_post_alert_outcomes_duckdb(batch1, db_path, parquet_export_path=pq_path)
    assert res1 == {"inserted": 15, "skipped_existing": 0, "total_rows": 15}
    res2 = grader.append_post_alert_outcomes_duckdb(batch2, db_path, parquet_export_path=pq_path)
    assert res2 == {"inserted": 15, "skipped_existing": 5, "total_rows": 30}
    assert pl.read_parquet(pq_path).height == 30

    # Compounding tuner payload: locked on <30 sample, authorized on full 30-alert/22-session FIT
    tuner_small = grader.build_compounding_tuner_payload(batch1)
    assert tuner_small.any_track_promotion_authorized is False
    assert tuner_small.order_eligible is False

    full_fit = grader.grade_post_alerts_duckdb(alerts, bars_df, mode="FIT_PREWALL")

    # Missing CPCV PBO must strictly fail closed even when sample/session/expectancy pass
    tuner_missing_pbo = grader.build_compounding_tuner_payload(full_fit)
    t1_no_pbo = tuner_missing_pbo.by_track[subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_no_pbo.mature_n == 30
    assert t1_no_pbo.nyse_sessions_observed == 22
    assert t1_no_pbo.coverage_ratio == 1.0
    assert t1_no_pbo.cpcv_pbo is None
    assert t1_no_pbo.promotion_authorized is False
    assert "MISSING_OR_INVALID_CPCV_PBO" in t1_no_pbo.promotion_refusal_reasons
    assert tuner_missing_pbo.any_track_promotion_authorized is False
    assert tuner_missing_pbo.mlflow_metrics["t1_promotion_authorized"] == 0.0

    # Valid OOS CPCV PBO (< 0.50) unlocks Track 1 while Track 2 remains locked
    tuner_full = grader.build_compounding_tuner_payload(
        full_fit,
        cpcv_pbo_by_track={subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 0.25},
    )
    t1_slice = tuner_full.by_track[subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    t2_slice = tuner_full.by_track[subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert t1_slice.mature_n == 30
    assert t1_slice.nyse_sessions_observed == 22
    assert t1_slice.coverage_ratio == 1.0
    assert t1_slice.cpcv_pbo == 0.25
    assert t1_slice.promotion_authorized is True
    assert t1_slice.promotion_refusal_reasons == ()
    assert t1_slice.optuna_objective_bps is not None and t1_slice.optuna_objective_bps > 0.0
    assert len(t1_slice.skfolio_return_series) == 30
    assert t2_slice.promotion_authorized is False
    assert tuner_full.any_track_promotion_authorized is True
    assert tuner_full.mlflow_metrics["t1_promotion_authorized"] == 1.0
    assert tuner_full.mlflow_metrics["t1_cpcv_pbo"] == 0.25
    assert tuner_full.mlflow_metrics["t1_coverage_ratio"] == 1.0
    assert tuner_full.mlflow_metrics["t2_promotion_authorized"] == 0.0
    assert tuner_full.order_eligible is False


def test_compounding_tuner_monotonic_objective_no_sign_inversion() -> None:
    """Chase-trap penalty strictly worsens optuna_objective_bps for negative, zero, & positive."""
    trap_rates = (0.0, 0.2, 0.481, 0.8, 1.0)
    for mean_net in (-198.94, -50.0, -1.0, 0.0, 10.0, 150.0):
        scores = [grader.compute_monotonic_optuna_objective_bps(mean_net, tr) for tr in trap_rates]
        assert scores[0] == round(mean_net, 4)
        for lo, hi in zip(scores, scores[1:], strict=False):
            assert hi < lo, f"Expected strictly decreasing objective for mean_net={mean_net}"

    # Verify W46C empirical case (-198.94 bps, 48.1% trap rate): strictly worse than -198.94!
    w46c_obj = grader.compute_monotonic_optuna_objective_bps(-198.94, 0.481)
    assert w46c_obj == pytest.approx(-246.7851, abs=1e-4)
    assert w46c_obj < -198.94

    # Strictly increasing in mean_net_bps across all fixed trap rates
    means = (-200.0, -50.0, -1.0, 0.0, 1.0, 50.0, 200.0)
    for tr in (0.0, 0.25, 0.5, 1.0):
        vals = [grader.compute_monotonic_optuna_objective_bps(m, tr) for m in means]
        for lo, hi in zip(vals, vals[1:], strict=False):
            assert hi > lo, f"Expected strictly increasing objective for trap_rate={tr}"

    # Invalid / bool / non-finite / out-of-range inputs fail closed with ValueError
    for bad_mean in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            grader.compute_monotonic_optuna_objective_bps(bad_mean, 0.2)  # type: ignore[arg-type]
    for bad_trap in (True, False, -0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            grader.compute_monotonic_optuna_objective_bps(10.0, bad_trap)  # type: ignore[arg-type]


def test_compounding_tuner_promotion_gate_fail_closed_matrix() -> None:
    """Verify every fail-closed promotion gate: expectancy, coverage, CPCV PBO, and FIT mode."""
    t1 = subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    t2 = subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME

    import pandas_market_calendars as mcal

    valid_nyse_days = [
        ts.date()
        for ts in mcal.get_calendar("NYSE").valid_days(
            start_date="2026-08-03", end_date="2026-09-30"
        )
    ]

    def _make_manifest(
        *,
        mode: grader.GradingMode = "FIT_PREWALL",
        total_alerts: int = 30,
        mature_n: int = 30,
        sessions: int = 22,
        mean_net_bps: str | None = "120.0000",
        trap_count: int = 0,
    ) -> grader.PostAlertGraderManifest:
        pending_cnt = max(0, total_alerts - mature_n)
        early_cnt = max(0, mature_n - trap_count)
        sess_days = valid_nyse_days[: max(1, sessions)]
        recs: list[grader.PostAlertGradedOutcome] = []
        mature_idx = 0
        for idx in range(early_cnt):
            day = sess_days[mature_idx % len(sess_days)]
            mature_idx += 1
            recs.append(
                grader.PostAlertGradedOutcome(
                    alert_id=f"m_early_{idx}",
                    symbol="NVDA",
                    track=t1,
                    side="LONG",
                    alert_ts_utc=f"{day.isoformat()}T14:30:00+00:00",
                    entry_price="100.00",
                    rule612_stop_price="98.00",
                    rule612_survived=True,
                    horizon_returns_bps={"T+60m": mean_net_bps},
                    mfe_bps="150.0000",
                    mae_bps="-20.0000",
                    net_bps=mean_net_bps,
                    net_r_multiple="0.6000",
                    time_to_mfe_secs=120.0,
                    classification="TRUE_EARLY_META_TREND",
                    highest_lossless_tier_reached="T1_BE_10BP",
                    mtf_agreement="FULL_ALIGN",
                )
            )
        for idx in range(trap_count):
            day = sess_days[mature_idx % len(sess_days)]
            mature_idx += 1
            recs.append(
                grader.PostAlertGradedOutcome(
                    alert_id=f"m_trap_{idx}",
                    symbol="NVDA",
                    track=t1,
                    side="LONG",
                    alert_ts_utc=f"{day.isoformat()}T14:35:00+00:00",
                    entry_price="100.00",
                    rule612_stop_price="98.00",
                    rule612_survived=False,
                    horizon_returns_bps={"T+60m": mean_net_bps},
                    mfe_bps="10.0000",
                    mae_bps="-120.0000",
                    net_bps=mean_net_bps,
                    net_r_multiple="-0.6000",
                    time_to_mfe_secs=15.0,
                    classification="POST_INCENTIVE_CHASE_TRAP",
                    highest_lossless_tier_reached="NONE",
                    mtf_agreement="OPTIONAL_UNAVAILABLE",
                    chase_flagged=True,
                )
            )
        for idx in range(pending_cnt):
            recs.append(
                grader.PostAlertGradedOutcome(
                    alert_id=f"m_pend_{idx}",
                    symbol="NVDA",
                    track=t1,
                    side="LONG",
                    alert_ts_utc="2026-09-15T14:40:00+00:00",
                    entry_price="100.00",
                    rule612_stop_price="98.00",
                    rule612_survived=True,
                    horizon_returns_bps={},
                    mfe_bps=None,
                    mae_bps=None,
                    net_bps=None,
                    net_r_multiple=None,
                    time_to_mfe_secs=None,
                    classification="PENDING_OUTCOME",
                    highest_lossless_tier_reached="NONE",
                    mtf_agreement="OPTIONAL_UNAVAILABLE",
                )
            )
        return grader.PostAlertGraderManifest(
            mode=mode,
            by_track={
                t1: grader.TrackGradeSummary(
                    track=t1,
                    total_alerts=total_alerts,
                    usable_denominator=mature_n,
                    nyse_sessions_observed=sessions,
                    classification_counts={
                        "TRUE_EARLY_META_TREND": early_cnt,
                        "POST_INCENTIVE_CHASE_TRAP": trap_count,
                        "FALSE_ALARM_NOISE": 0,
                        "PENDING_OUTCOME": pending_cnt,
                    },
                    mean_net_bps=mean_net_bps,
                    mean_mfe_bps="150.0000" if mature_n > 0 else None,
                    mean_mae_bps="-20.0000" if mature_n > 0 else None,
                    mean_r_multiple="0.6000" if mature_n > 0 else None,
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

    # 1. Negative expectancy refused even with 30n, 22 sessions, 100% coverage, PBO=0.15
    neg = grader.build_compounding_tuner_payload(
        _make_manifest(mean_net_bps="-198.9400", trap_count=15),
        cpcv_pbo_by_track={t1: 0.15},
    )
    assert neg.by_track[t1].promotion_authorized is False
    neg_obj = neg.by_track[t1].optuna_objective_bps
    assert neg_obj is not None and neg_obj < -198.94
    assert "NON_POSITIVE_MEAN_NET_BPS" in neg.by_track[t1].promotion_refusal_reasons
    assert "NON_POSITIVE_OPTUNA_OBJECTIVE_BPS" in neg.by_track[t1].promotion_refusal_reasons

    # 2. Small positive mean_net (+10 bps) with 50% chase traps -> negative objective -> refused
    trapped = grader.build_compounding_tuner_payload(
        _make_manifest(mean_net_bps="10.0000", trap_count=15),
        cpcv_pbo_by_track={t1: 0.15},
    )
    assert trapped.by_track[t1].optuna_objective_bps == pytest.approx(-2.5, abs=1e-4)
    assert trapped.by_track[t1].promotion_authorized is False
    assert "NON_POSITIVE_OPTUNA_OBJECTIVE_BPS" in trapped.by_track[t1].promotion_refusal_reasons

    # 3. Low coverage (30/55 = 54.5% < 60%) refused even with valid PBO & positive expectancy
    low_cov = grader.build_compounding_tuner_payload(
        _make_manifest(total_alerts=55, mature_n=30),
        cpcv_pbo_by_track={t1: 0.15},
    )
    assert low_cov.by_track[t1].coverage_ratio == pytest.approx(30.0 / 55.0, abs=1e-5)
    assert low_cov.by_track[t1].promotion_authorized is False
    assert "LOW_MATURE_COVERAGE" in low_cov.by_track[t1].promotion_refusal_reasons

    # 4. Exact 60% coverage (30/50) with PBO=0.0 passes
    exact_cov = grader.build_compounding_tuner_payload(
        _make_manifest(total_alerts=50, mature_n=30),
        cpcv_pbo_by_track={t1: 0.0},
    )
    assert exact_cov.by_track[t1].promotion_authorized is True
    assert exact_cov.by_track[t1].cpcv_pbo == 0.0

    # 5. High / boundary / invalid CPCV PBO all fail closed
    for bad_pbo in (None, 0.50, 0.72, -0.01, 1.05, True, False, float("nan"), float("inf")):
        res = grader.build_compounding_tuner_payload(
            _make_manifest(),
            cpcv_pbo_by_track={t1: bad_pbo},  # type: ignore[dict-item]
        )
        assert res.by_track[t1].promotion_authorized is False, f"Should refuse pbo={bad_pbo!r}"
        assert res.any_track_promotion_authorized is False

    # 6. LIVE_RECORD_SHADOW mode refused even if all numeric metrics pass
    shadow = grader.build_compounding_tuner_payload(
        _make_manifest(mode="LIVE_RECORD_SHADOW"),
        cpcv_pbo_by_track={t1: 0.10},
    )
    assert shadow.by_track[t1].promotion_authorized is False
    assert "NON_FIT_MODE" in shadow.by_track[t1].promotion_refusal_reasons

    # 7. Invalid threshold arguments raise ValueError
    with pytest.raises(ValueError):
        grader.build_compounding_tuner_payload(_make_manifest(), min_coverage_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        grader.build_compounding_tuner_payload(_make_manifest(), max_cpcv_pbo=0.0)


def test_early_rth_time_of_day_track_routing_and_adv_handling() -> None:
    """Early-RTH TOD normalization routes liquid >=$10 movers to Track 1 while preserving <$10."""
    # EDT (UTC-4): 2026-09-25 09:35 EDT == 13:35Z; EST (UTC-5): 2026-12-16 09:35 EST == 14:35Z
    ts_0935_edt = _utc_ns("2026-09-25T13:35:00Z")
    ts_0935_est = _utc_ns("2026-12-16T14:35:00Z")
    ts_093005_edt = _utc_ns("2026-09-25T13:30:05Z")
    ts_premarket = _utc_ns("2026-09-25T12:30:00Z")  # 08:30 EDT
    ts_weekend = _utc_ns("2026-09-26T14:00:00Z")  # Saturday

    expected_5m_frac = 5.0 / 390.0
    assert subsec.compute_rth_elapsed_fraction(ts_0935_edt) == pytest.approx(expected_5m_frac)
    assert subsec.compute_rth_elapsed_fraction(ts_0935_est) == pytest.approx(expected_5m_frac)
    # 5-second opening print clamped to 5-minute floor to prevent microsecond inflation
    assert subsec.compute_rth_elapsed_fraction(ts_093005_edt) == pytest.approx(expected_5m_frac)
    assert subsec.compute_rth_elapsed_fraction(ts_premarket) == 1.0
    assert subsec.compute_rth_elapsed_fraction(ts_weekend) == 1.0
    assert subsec.compute_rth_elapsed_fraction(ts_0935_edt, session="PREMARKET") == 1.0

    # Liquid $140 tech stock at 09:35 ET with $2.5M intraday vol ($195M pace) -> Track 1
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=2_500_000.0,
            spread_bps=4.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=2_500_000.0,
            spread_bps=4.0,
            as_of_ns=ts_0935_est,
        )
        == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )

    # Without as_of_ns or adv_dollar_vol, raw $2.5M remains fail-closed Track 2
    assert (
        subsec.classify_symbol_track(last_price=140.0, dollar_vol=2_500_000.0, spread_bps=4.0)
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # Thin $15 stock at 09:35 ET with $50k vol ($3.9M pace < $15M) stays Track 2
    assert (
        subsec.classify_symbol_track(
            last_price=15.0,
            dollar_vol=50_000.0,
            spread_bps=8.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # Sub-$10 small-cap ALWAYS stays Track 2 even with high early-RTH vol or high ADV
    assert (
        subsec.classify_symbol_track(
            last_price=6.50,
            dollar_vol=5_000_000.0,
            spread_bps=4.0,
            adv_dollar_vol=100_000_000.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # Premarket uses adv_dollar_vol cleanly (and fails closed to Track 2 without it)
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=1_000_000.0,
            spread_bps=6.0,
            as_of_ns=ts_premarket,
            session="PREMARKET",
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=1_000_000.0,
            spread_bps=6.0,
            adv_dollar_vol=50_000_000.0,
            as_of_ns=ts_premarket,
            session="PREMARKET",
        )
        == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )

    # Known low-ADV ($3M) stock with $400k 5m burst stays Track 2 (ADV anchors structural tier)
    assert (
        subsec.classify_symbol_track(
            last_price=12.0,
            dollar_vol=400_000.0,
            spread_bps=8.0,
            adv_dollar_vol=3_000_000.0,
            as_of_ns=ts_0935_edt,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )

    # End-to-end evaluate_subsecond_ignition at 09:35 EDT routes $140 / $2.5M to Track 1
    t_early, q_early = _make_buy_burst(
        ts_0935_edt - 4 * _NS, base_price=140.0, n_trades=8, size=600.0, spread=0.04
    )
    snap_early = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_early,
        quotes=q_early,
        as_of_ns=ts_0935_edt,
        baseline_5s_volume=800.0,
        session_dollar_vol=2_500_000.0,
        daily_change_pct=2.1,
        vwap_z=0.6,
    )
    assert snap_early.track == subsec.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert snap_early.rth_elapsed_fraction == pytest.approx(expected_5m_frac, abs=1e-5)
    assert snap_early.ignition_fired is True
    assert snap_early.order_eligible is False

    # Fail-closed on bool / NaN / negative spread / bad fraction
    assert (
        subsec.classify_symbol_track(last_price=True, dollar_vol=50_000_000.0, spread_bps=4.0)
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(last_price=140.0, dollar_vol=50_000_000.0, spread_bps=-1.0)
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=50_000_000.0,
            spread_bps=4.0,
            adv_dollar_vol=float("nan"),
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )
    assert (
        subsec.classify_symbol_track(
            last_price=140.0,
            dollar_vol=2_500_000.0,
            spread_bps=4.0,
            rth_elapsed_fraction=0.0,
        )
        == subsec.TRACK_2_SMALL_CAP_EARLY_EXTREME
    )


def test_skchange_explicit_backend_status_no_silent_import_swallow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit skchange status distinguishes skipped, ran, and unavailable ImportError."""
    import builtins

    t0 = _utc_ns("2026-09-25T14:00:00Z")

    # 1. Insufficient trades (< 10) reports SKIPPED_INSUFFICIENT_TRADES explicitly
    t_short, q_short = _make_buy_burst(t0, base_price=140.0, n_trades=8, size=600.0, spread=0.04)
    snap_short = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=t_short,
        quotes=q_short,
        as_of_ns=t0 + 4 * _NS,
        baseline_5s_volume=800.0,
        session_dollar_vol=450_000_000.0,
    )
    assert snap_short.skchange_regime_break is False
    assert snap_short.skchange_backend_status == "SKIPPED_INSUFFICIENT_TRADES"
    assert snap_short.skchange_backend_detail == "valid_trades=8<min_required=10"

    # 2. Simulate missing skchange ImportError -> explicit UNAVAILABLE_IMPORT_ERROR (never silent!)
    quotes: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    for i in range(60):
        q_ts = t0 + i * 500_000_000
        t_ts = q_ts + 100_000_000
        bid = 100.00 + (0.0 if i < 30 else (i - 30) * 0.02)
        ask = bid + 0.04
        quotes.append(
            {
                "ts_ns": q_ts,
                "bid": bid,
                "ask": ask,
                "bid_size": 500.0 if i < 30 else 1500.0,
                "ask_size": 1200.0 if i < 30 else 300.0,
            }
        )
        trades.append(
            {
                "ts_ns": t_ts,
                "price": bid if i < 30 else ask,
                "size": 120.0 if i < 30 else 1800.0,
            }
        )

    real_import = builtins.__import__

    def _block_skchange(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "skchange" or name.startswith("skchange."):
            raise ImportError("No module named 'skchange'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_skchange)
    snap_missing = subsec.evaluate_subsecond_ignition(
        symbol="NVDA",
        trades=pl.DataFrame(trades),
        quotes=pl.DataFrame(quotes),
        as_of_ns=t0 + 60 * 500_000_000,
        baseline_5s_volume=800.0,
        session_dollar_vol=500_000_000.0,
        daily_change_pct=2.5,
        vwap_z=0.7,
    )
    assert snap_missing.river_adwin_changepoint is True
    assert snap_missing.skchange_regime_break is False
    assert snap_missing.skchange_backend_status == "UNAVAILABLE_IMPORT_ERROR"
    assert snap_missing.skchange_backend_detail is not None
    assert "ImportError" in snap_missing.skchange_backend_detail
    assert "skchange" in snap_missing.skchange_backend_detail

    # 3. Invalid bool hyperparameters fail closed with ValueError
    classified_short = subsec.classify_lee_ready_strict_pit(t_short, q_short)
    with pytest.raises(ValueError):
        subsec.detect_subsecond_changepoints_with_status(
            classified_short,
            adwin_delta=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        subsec.detect_subsecond_changepoints_with_status(
            classified_short,
            skchange_min_segment_length=True,  # type: ignore[arg-type]
        )
