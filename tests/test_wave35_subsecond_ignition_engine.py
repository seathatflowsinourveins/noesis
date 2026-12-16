"""Comprehensive deterministic, zero-lookahead, parity & property tests for Wave 35.

Covers:
1. Textbook Lee-Ready (1991) quote-test + upstream ML4T tick-test tiebreak & invalid NBBO handling.
2. Cont-Kukanov-Stoikov (2014) OFI exact formula verification + Polars vs DuckDB parity (< 1e-9).
3. One-sided order-submission tick sweep streaks, streak dominance & quote-lag sweep override.
4. VPIN (Easley, Lopez de Prado & O'Hara 2012) exact volume-clock bucketing & BVC cross-check.
5. Strict zero-lookahead / prefix-invariance proofs (future mutations at t + 1ns).
6. Turning-point early ignition vs explicit POST_INCENTIVE_CHASE_REJECT (H128, VWAP %, VWAP sigma,
   prior-55s extension, climax wick, PFE-style green-candle distribution, NWGL-style +38% VWAP).
7. MTF non-delaying proof (ignition state/score/timestamp invariant to MTF presence or conflict).
8. Track 1 vs Track 2 live cross-universe ranking, Polars/DuckDB XS parity, and symbol-tiered
   lossless strategy profiles delegating Rule-612 math strictly to risk.py & engine.py.
9. Historical SIP/Parquet replay, Alpaca-py client ingestion, Wave 30 / Wave 32 compounding hooks,
   DuckDB SQL sealed-holdout CHECK guards, mature_n >= 30 floor, and risk.py SHA-256 tamper block.
10. Hypothesis property-based tests (prefix invariance, OFI parity, VPIN bounds, Rule-612 stop cap).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.models import Quote, Trade
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from tier0_sota import risk as _risk
from tier0_sota.tv.subsecond_ignition_engine import (
    EXPECTED_RISK_KERNEL_SHA256,
    LIVE_EXECUTION_ENABLED,
    MAC_BROKER_PORTS,
    ORDER_ELIGIBLE,
    PAPER_ONLY,
    SEMI_AUTO_CONFIRMED,
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    AlertSide,
    GradedPostAlertOutcome,
    IgnitionSafetyError,
    LosslessStrategyProfile,
    RiskKernelImmutabilityError,
    SubSecondCompoundingHook,
    SubSecondIgnitionConfig,
    SymbolMetadata,
    SymbolQualityTier,
    TrackName,
    build_compounding_tuning_feedback,
    build_w30_staged_presets_payload,
    classify_symbol_track_and_tier,
    compute_universe_xs_ranks_polars,
    evaluate_subsecond_ignition,
    rank_subsecond_universe,
    replay_sip_parquet_to_ignition,
    route_symbol_tiered_lossless_profile,
    to_w30_staged_preset_record,
    to_w32_canonical_event_row,
    to_w32_entry_quote_row,
    verify_manifest_sha256,
    verify_risk_kernel_sha256,
    write_w30_staged_presets_atomic,
)
from tier0_sota.tv.subsecond_microstructure import (
    MicrostructureCausalError,
    SealedHoldoutViolationError,
    classify_lee_ready_polars,
    compute_bvc_vpin_from_bars,
    compute_cks_ofi_polars,
    compute_subsecond_microstructure_snapshot,
    compute_vpin_from_classified_trades,
    fetch_alpaca_sip_trades_and_quotes,
    normalize_quotes_frame,
    normalize_trades_frame,
    ns_to_utc_datetime,
    select_alpaca_sip_feed_plan,
)

# Pre-wall RTH anchor: Tuesday 2026-09-15 10:00:00 ET = 14:00:00 UTC
T0_RTH = datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC)


def _duckdb_cks_ofi_oracle(quotes: pl.DataFrame | list[dict[str, Any]]) -> pl.DataFrame:
    """Independent DuckDB SQL oracle for Cont-Kukanov-Stoikov (2014) OFI parity tests."""
    qdf = normalize_quotes_frame(quotes)
    if qdf.is_empty():
        return compute_cks_ofi_polars(qdf)
    ordered = qdf.with_row_index("_seq").sort(["symbol", "ts_ns", "_seq"])
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET enable_external_access = false")
        con.register("quotes_in", ordered.to_arrow())
        sql = """
        WITH classified AS (
            SELECT
                symbol, ts_ns, bid_price, bid_size, ask_price, ask_size, conditions, _seq,
                CAST(
                    (TIMESTAMP '1970-01-01 00:00:00+00' + INTERVAL (ts_ns // 1000) MICROSECOND)
                    AT TIME ZONE 'America/New_York' AS DATE
                ) AS et_date,
                CASE
                    WHEN (bid_price <= 0 OR bid_size <= 0) AND (ask_price <= 0 OR ask_size <= 0)
                        THEN 'MISSING'
                    WHEN list_has_any(string_split(COALESCE(conditions, ''), ','), ['L', 'N', 'U'])
                        THEN 'NON_FIRM'
                    WHEN (bid_price <= 0 OR bid_size <= 0) OR (ask_price <= 0 OR ask_size <= 0)
                        THEN 'ONE_SIDED'
                    WHEN ask_price < bid_price THEN 'CROSSED'
                    WHEN ask_price = bid_price THEN 'LOCKED'
                    ELSE 'TWO_SIDED_VALID'
                END AS quote_book_state
            FROM quotes_in
        ),
        lagged AS (
            SELECT *,
                LAG(quote_book_state) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_state,
                LAG(ts_ns) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_ts,
                LAG(et_date) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_et_date,
                LAG(bid_price) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_bp,
                LAG(bid_size) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_bs,
                LAG(ask_price) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_ap,
                LAG(ask_size) OVER (PARTITION BY symbol ORDER BY ts_ns, _seq) AS prev_asz
            FROM classified
        ),
        flows AS (
            SELECT
                symbol, ts_ns, bid_price, bid_size, ask_price, ask_size, conditions,
                quote_book_state, _seq,
                CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                    THEN (bid_price + ask_price) * 0.5 ELSE NULL END AS mid_price,
                CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                    THEN ((ask_price - bid_price) / ((bid_price + ask_price) * 0.5)) * 10000.0
                    ELSE NULL END AS spread_bps,
                CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                    THEN (bid_size - ask_size) / (bid_size + ask_size)
                    ELSE NULL END AS book_imbalance,
                CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                    THEN (bid_price * ask_size + ask_price * bid_size) / (bid_size + ask_size)
                    ELSE NULL END AS weighted_mid,
                CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                          AND prev_state = 'TWO_SIDED_VALID'
                          AND prev_ts IS NOT NULL
                          AND (ts_ns - prev_ts) <= 300000000000
                          AND et_date = prev_et_date
                    THEN (CASE WHEN bid_price >= prev_bp THEN bid_size ELSE 0.0 END)
                       - (CASE WHEN bid_price <= prev_bp THEN prev_bs ELSE 0.0 END)
                    ELSE 0.0 END AS ofi_bid_flow,
                CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                          AND prev_state = 'TWO_SIDED_VALID'
                          AND prev_ts IS NOT NULL
                          AND (ts_ns - prev_ts) <= 300000000000
                          AND et_date = prev_et_date
                    THEN (CASE WHEN ask_price <= prev_ap THEN ask_size ELSE 0.0 END)
                       - (CASE WHEN ask_price >= prev_ap THEN prev_asz ELSE 0.0 END)
                    ELSE 0.0 END AS ofi_ask_flow,
                CAST(
                    CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                              AND prev_state = 'TWO_SIDED_VALID'
                              AND prev_ts IS NOT NULL
                              AND (ts_ns - prev_ts) <= 300000000000
                              AND et_date = prev_et_date
                              AND bid_price > prev_bp AND ask_price >= prev_ap
                         THEN 1 ELSE 0 END AS TINYINT
                ) AS bid_step_up,
                CAST(
                    CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                              AND prev_state = 'TWO_SIDED_VALID'
                              AND prev_ts IS NOT NULL
                              AND (ts_ns - prev_ts) <= 300000000000
                              AND et_date = prev_et_date
                              AND ask_price < prev_ap AND bid_price <= prev_bp
                         THEN 1 ELSE 0 END AS TINYINT
                ) AS ask_step_down
            FROM lagged
        )
        SELECT
            symbol, ts_ns, bid_price, bid_size, ask_price, ask_size, conditions,
            quote_book_state, mid_price, spread_bps, book_imbalance, weighted_mid,
            CASE WHEN quote_book_state = 'TWO_SIDED_VALID'
                THEN ((weighted_mid - mid_price) / mid_price) * 10000.0
                ELSE NULL END AS microprice_edge_bps,
            ofi_bid_flow, ofi_ask_flow,
            ofi_bid_flow - ofi_ask_flow AS ofi_event,
            ABS(ofi_bid_flow) + ABS(ofi_ask_flow) AS ofi_abs_flow,
            bid_step_up, ask_step_down
        FROM flows
        ORDER BY symbol, ts_ns, _seq
        """
        return con.sql(sql).pl()
    finally:
        con.close()


def _duckdb_xs_ranks_oracle(frame: pl.DataFrame) -> pl.DataFrame:
    """Independent DuckDB SQL oracle for cross-sectional percentile rank parity tests."""
    if frame.is_empty():
        return compute_universe_xs_ranks_polars(frame)
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET enable_external_access = false")
        con.register("universe_in", frame.to_arrow())
        sql = """
        WITH stats AS (SELECT COUNT(*) AS n FROM universe_in),
        ranked AS (
            SELECT
                symbol,
                AVG(rn_ret) OVER (PARTITION BY abs_return_5s_bps) AS avg_ret,
                AVG(rn_rvol) OVER (PARTITION BY rvol_5s_filled) AS avg_rvol,
                AVG(rn_ofi) OVER (PARTITION BY abs_ofi_norm_5s) AS avg_ofi,
                AVG(rn_score) OVER (PARTITION BY early_ignition_score) AS avg_score
            FROM (
                SELECT
                    symbol, abs_return_5s_bps, rvol_5s_filled,
                    abs_ofi_norm_5s, early_ignition_score,
                    ROW_NUMBER() OVER (ORDER BY abs_return_5s_bps ASC, symbol ASC) AS rn_ret,
                    ROW_NUMBER() OVER (ORDER BY rvol_5s_filled ASC, symbol ASC) AS rn_rvol,
                    ROW_NUMBER() OVER (ORDER BY abs_ofi_norm_5s ASC, symbol ASC) AS rn_ofi,
                    ROW_NUMBER() OVER (ORDER BY early_ignition_score ASC, symbol ASC) AS rn_score
                FROM universe_in
            ) sub
        )
        SELECT
            r.symbol,
            CASE WHEN s.n <= 1 THEN 1.0 ELSE (r.avg_ret - 1.0) / (s.n - 1.0) END
                AS xs_pct_rank_5s_return,
            CASE WHEN s.n <= 1 THEN 1.0 ELSE (r.avg_rvol - 1.0) / (s.n - 1.0) END
                AS xs_pct_rank_rvol_5s,
            CASE WHEN s.n <= 1 THEN 1.0 ELSE (r.avg_ofi - 1.0) / (s.n - 1.0) END
                AS xs_pct_rank_abs_ofi_5s,
            CASE WHEN s.n <= 1 THEN 1.0 ELSE (r.avg_score - 1.0) / (s.n - 1.0) END
                AS xs_pct_rank_ignition_score
        FROM ranked r CROSS JOIN stats s ORDER BY r.symbol
        """
        return con.sql(sql).pl()
    finally:
        con.close()


def _build_calm_plus_ignition_stream(
    *,
    symbol: str,
    base_price: float = 100.0,
    side: str = "LONG",
    t_end: datetime = T0_RTH + timedelta(seconds=65),
    burst_trades: int = 8,
    burst_size: float = 200.0,
    calm_size: float = 40.0,
    spread_dollars: float = 0.02,
    prior_drift_per_step: float = 0.0,
    burst_step_dollars: float = 0.02,
    include_iso: bool = True,
    with_opposing_churn: bool = False,
    quote_lag_ofi_negative: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic 60s calm baseline + 5s one-sided order-submission ignition stream."""
    trades: list[dict[str, Any]] = []
    quotes: list[dict[str, Any]] = []
    sign = 1.0 if side == "LONG" else -1.0

    # 60 seconds of calm alternating two-sided baseline (t_end - 60s .. t_end - 6s)
    px = base_price
    for sec in range(60, 5, -5):
        ts = t_end - timedelta(seconds=sec)
        half = spread_dollars * 0.5
        quotes.append(
            {
                "symbol": symbol,
                "timestamp": ts - timedelta(milliseconds=50),
                "bid_price": round(px - half, 4),
                "bid_size": 500.0,
                "ask_price": round(px + half, 4),
                "ask_size": 500.0,
                "conditions": "",
            }
        )
        alt = 1.0 if (sec // 5) % 2 == 0 else -1.0
        trades.append(
            {
                "symbol": symbol,
                "timestamp": ts,
                "price": round(px + alt * half, 4),
                "size": calm_size,
                "exchange": "Q",
                "conditions": "",
            }
        )
        px = round(px + sign * prior_drift_per_step, 4)

    # Current 5 seconds (t_end - 4.5s .. t_end): one-sided burst
    half = spread_dollars * 0.5
    for i in range(burst_trades):
        offset_ms = int(4500 - (i * (4500 / max(1, burst_trades))))
        ts = t_end - timedelta(milliseconds=offset_ms)
        if with_opposing_churn:
            is_dom = (i % 5) < 3
            step_sign = sign if is_dom else -sign
        else:
            step_sign = sign

        if quote_lag_ofi_negative:
            q_bid = round(px - half, 4)
            q_ask = round(px + half, 4)
            quotes.append(
                {
                    "symbol": symbol,
                    "timestamp": ts - timedelta(milliseconds=20),
                    "bid_price": q_bid,
                    "bid_size": 490.0 if i % 2 == 1 else 500.0,
                    "ask_price": q_ask,
                    "ask_size": 505.0 if i % 2 == 1 else 500.0,
                    "conditions": "",
                }
            )
            trade_px = q_ask if step_sign > 0 else q_bid
        else:
            px = round(px + step_sign * burst_step_dollars, 4)
            q_bid = round(px - half, 4)
            q_ask = round(px + half, 4)
            quotes.append(
                {
                    "symbol": symbol,
                    "timestamp": ts - timedelta(milliseconds=20),
                    "bid_price": q_bid,
                    "bid_size": 900.0 if step_sign > 0 else 200.0,
                    "ask_price": q_ask,
                    "ask_size": 200.0 if step_sign > 0 else 900.0,
                    "conditions": "",
                }
            )
            trade_px = q_ask if step_sign > 0 else q_bid

        trades.append(
            {
                "symbol": symbol,
                "timestamp": ts,
                "price": trade_px,
                "size": burst_size,
                "exchange": "Q",
                "conditions": "F" if (include_iso and i % 2 == 0) else "",
            }
        )
    return trades, quotes


# ---------------------------------------------------------------------------
# 1. Lee-Ready Aggressor Classification & Quote Integrity Tests
# ---------------------------------------------------------------------------


def test_lee_ready_quote_test_midpoint_ieee754_and_tick_rule_tiebreak() -> None:
    """Verify Lee-Ready quote test, IEEE-754 midpoint tiebreak, and invalid NBBO superseding."""
    t0 = T0_RTH
    quotes = [
        # Valid NBBO at t=0: 0.10 x 0.20 (IEEE-754 (0.1+0.2)/2 = 0.15000000000000002)
        {
            "symbol": "TEST",
            "timestamp": t0,
            "bid_price": 0.10,
            "bid_size": 100.0,
            "ask_price": 0.20,
            "ask_size": 100.0,
            "conditions": "",
        },
        # Valid NBBO at t=2s: 100.00 x 100.02 (mid 100.01)
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(seconds=2),
            "bid_price": 100.00,
            "bid_size": 300.0,
            "ask_price": 100.02,
            "ask_size": 100.0,
            "conditions": "",
        },
        # Crossed quote at t=4s MUST supersede t=2s valid quote (never leak t=2s forward)
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(seconds=4),
            "bid_price": 100.05,
            "bid_size": 100.0,
            "ask_price": 100.01,
            "ask_size": 100.0,
            "conditions": "",
        },
        # Non-firm quote with spaces around comma at t=5s
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(seconds=5),
            "bid_price": 100.00,
            "bid_size": 100.0,
            "ask_price": 100.02,
            "ask_size": 100.0,
            "conditions": " l , n ",
        },
    ]
    trades = [
        # t=0.5s: exact midpoint 0.15, first trade -> tick_rule=0 -> UNCLASSIFIED
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(milliseconds=500),
            "price": 0.15,
            "size": 10.0,
        },
        # t=1.0s: 0.18 > mid 0.15 -> +1 QUOTE_TEST
        {"symbol": "TEST", "timestamp": t0 + timedelta(seconds=1), "price": 0.18, "size": 20.0},
        # t=1.5s: exact midpoint 0.15 < prev 0.18 -> downtick -> -1 TICK_TEST
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(milliseconds=1500),
            "price": 0.15,
            "size": 30.0,
        },
        # t=2.5s: 100.02 >= ask -> +1 QUOTE_TEST (aggressive sweep + ISO + TRF)
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(milliseconds=2500),
            "price": 100.02,
            "size": 50.0,
            "exchange": "D",
            "conditions": "F",
        },
        # t=3.0s: exact midpoint 100.01 < prev 100.02 -> -1 TICK_TEST
        {"symbol": "TEST", "timestamp": t0 + timedelta(seconds=3), "price": 100.01, "size": 40.0},
        # t=3.5s: exact midpoint 100.01 == prev 100.01 -> zero-downtick carries -1
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(milliseconds=3500),
            "price": 100.01,
            "size": 40.0,
        },
        # t=4.5s: CROSSED quote -> tick test (uptick +1)
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(milliseconds=4500),
            "price": 100.03,
            "size": 25.0,
        },
        # t=5.5s: NON_FIRM quote -> tick test (zero-uptick +1)
        {
            "symbol": "TEST",
            "timestamp": t0 + timedelta(milliseconds=5500),
            "price": 100.03,
            "size": 25.0,
        },
        # t=20.0s: stale quote (age 15s > 5s) -> STALE, tick test (downtick -1)
        {"symbol": "TEST", "timestamp": t0 + timedelta(seconds=20), "price": 99.99, "size": 25.0},
    ]

    res = classify_lee_ready_polars(trades, quotes, max_quote_age_sec=5.0)
    rows = res.to_dicts()
    assert [r["aggressor_side"] for r in rows] == [0, 1, -1, 1, -1, -1, 1, 1, -1]
    assert [r["lee_ready_method"] for r in rows] == [
        "UNCLASSIFIED",
        "QUOTE_TEST",
        "TICK_TEST",
        "QUOTE_TEST",
        "TICK_TEST",
        "TICK_TEST",
        "TICK_TEST",
        "TICK_TEST",
        "TICK_TEST",
    ]
    assert rows[3]["is_aggressive_sweep"] is True
    assert rows[3]["is_iso_sweep"] is True
    assert rows[3]["is_trf_darkpool"] is True
    assert rows[6]["quote_book_state"] == "CROSSED"
    assert rows[7]["quote_book_state"] == "NON_FIRM"
    assert rows[8]["quote_book_state"] == "STALE"
    assert [r["signed_sweep_streak"] for r in rows] == [0, 1, -1, 1, -1, -2, 1, 2, -1]


def test_lee_ready_strict_preceding_and_negative_delay_rejection() -> None:
    """Verify strict_preceding_quote excludes same-ns quote and negative delay fails closed."""
    t0 = T0_RTH
    quotes = [
        {
            "symbol": "NVDA",
            "timestamp": t0,
            "bid_price": 100.0,
            "bid_size": 100.0,
            "ask_price": 100.02,
            "ask_size": 100.0,
        }
    ]
    trades = [{"symbol": "NVDA", "timestamp": t0, "price": 100.02, "size": 50.0}]

    res_le = classify_lee_ready_polars(trades, quotes, strict_preceding_quote=False)
    res_lt = classify_lee_ready_polars(trades, quotes, strict_preceding_quote=True)
    assert res_le.get_column("lee_ready_method")[0] == "QUOTE_TEST"
    assert res_lt.get_column("quote_book_state")[0] == "MISSING"
    assert res_lt.get_column("lee_ready_method")[0] == "UNCLASSIFIED"

    with pytest.raises(MicrostructureCausalError):
        classify_lee_ready_polars(trades, quotes, quote_delay_ns=-1)
    with pytest.raises(MicrostructureCausalError):
        classify_lee_ready_polars(
            trades, quotes, max_quote_age_sec=5.0, quote_delay_ns=6_000_000_000
        )


# ---------------------------------------------------------------------------
# 2. Cont-Kukanov-Stoikov (2014) OFI Analytical + Polars/DuckDB Parity
# ---------------------------------------------------------------------------


def test_cks_ofi_analytical_cases_and_polars_duckdb_exact_parity() -> None:
    """Verify every CKS (2014) price/size transition case and < 1e-9 Polars/DuckDB parity."""
    t0 = T0_RTH
    quotes = [
        {
            "symbol": "NVDA",
            "timestamp": t0,
            "bid_price": 100.00,
            "bid_size": 100.0,
            "ask_price": 100.02,
            "ask_size": 200.0,
        },
        # Bid up (+150), ask up (-200) => OFI = +350
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=1),
            "bid_price": 100.01,
            "bid_size": 150.0,
            "ask_price": 100.03,
            "ask_size": 120.0,
        },
        # Same bid (+30), same ask (+50) => OFI = -20
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=2),
            "bid_price": 100.01,
            "bid_size": 180.0,
            "ask_price": 100.03,
            "ask_size": 170.0,
        },
        # Bid down (-180), ask down (+90) => OFI = -270
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=3),
            "bid_price": 100.00,
            "bid_size": 300.0,
            "ask_price": 100.02,
            "ask_size": 90.0,
        },
        # Crossed quote resets baseline -> OFI = 0
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=4),
            "bid_price": 100.05,
            "bid_size": 100.0,
            "ask_price": 100.01,
            "ask_size": 100.0,
        },
        # Recovery after broken book -> prev_valid=False so OFI = 0
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=5),
            "bid_price": 100.00,
            "bid_size": 250.0,
            "ask_price": 100.02,
            "ask_size": 250.0,
        },
        # Isolated second symbol
        {
            "symbol": "AMD",
            "timestamp": t0,
            "bid_price": 50.00,
            "bid_size": 400.0,
            "ask_price": 50.02,
            "ask_size": 100.0,
        },
        {
            "symbol": "AMD",
            "timestamp": t0 + timedelta(seconds=1),
            "bid_price": 50.01,
            "bid_size": 500.0,
            "ask_price": 50.02,
            "ask_size": 80.0,
        },
    ]

    df_pl = compute_cks_ofi_polars(quotes)
    df_db = _duckdb_cks_ofi_oracle(quotes)

    assert df_pl.shape == df_db.shape
    assert (
        df_pl.get_column("quote_book_state").to_list()
        == df_db.get_column("quote_book_state").to_list()
    )

    nvda_ofi = df_pl.filter(pl.col("symbol") == "NVDA").get_column("ofi_event").to_list()
    assert nvda_ofi == pytest.approx([0.0, 350.0, -20.0, -270.0, 0.0, 0.0], abs=1e-12)
    amd_ofi = df_pl.filter(pl.col("symbol") == "AMD").get_column("ofi_event").to_list()
    assert amd_ofi == pytest.approx([0.0, 520.0], abs=1e-12)

    parity_cols = (
        "mid_price",
        "spread_bps",
        "book_imbalance",
        "weighted_mid",
        "microprice_edge_bps",
        "ofi_bid_flow",
        "ofi_ask_flow",
        "ofi_event",
        "ofi_abs_flow",
    )
    for col in parity_cols:
        for a, b in zip(
            df_pl.get_column(col).to_list(), df_db.get_column(col).to_list(), strict=True
        ):
            if a is None or b is None:
                assert a is None and b is None
            else:
                assert abs(float(a) - float(b)) < 1e-9, f"Mismatch on {col}: {a} vs {b}"


# ---------------------------------------------------------------------------
# 3. VPIN Exact Volume-Clock & BVC Verification
# ---------------------------------------------------------------------------


def test_vpin_exact_bucket_splitting_and_open_bucket_isolation() -> None:
    """Verify exact piecewise-linear VPIN bucket splitting and zero open-bucket leakage."""
    t0 = T0_RTH
    quotes = [
        {
            "symbol": "MU",
            "timestamp": t0,
            "bid_price": 100.00,
            "bid_size": 500.0,
            "ask_price": 100.02,
            "ask_size": 500.0,
        }
    ]
    # Bucket size V = 100; completed buckets = [100B/0S, 50B/50S, 0B/100S, 100B/0S, 100B/0S]
    trades = [
        {
            "symbol": "MU",
            "timestamp": t0 + timedelta(milliseconds=100),
            "price": 100.02,
            "size": 150.0,
        },
        {
            "symbol": "MU",
            "timestamp": t0 + timedelta(milliseconds=200),
            "price": 100.00,
            "size": 150.0,
        },
        {
            "symbol": "MU",
            "timestamp": t0 + timedelta(milliseconds=300),
            "price": 100.02,
            "size": 250.0,
        },
    ]
    classified = classify_lee_ready_polars(trades, quotes)
    snap = compute_vpin_from_classified_trades(
        classified, symbol="MU", bucket_volume=100.0, window_buckets=5, min_buckets=5
    )
    assert snap.vpin_ready is True
    assert snap.completed_buckets == 5
    assert snap.open_bucket_fill_ratio == pytest.approx(0.50, abs=1e-12)
    assert snap.vpin == pytest.approx(0.80, abs=1e-12)
    assert snap.signed_vpin_flow == pytest.approx(0.40, abs=1e-12)

    immature = compute_vpin_from_classified_trades(
        classified.head(1), symbol="MU", bucket_volume=100.0, window_buckets=5, min_buckets=5
    )
    assert immature.vpin_ready is False
    assert immature.vpin is None
    assert immature.completed_buckets == 1

    bvc = compute_bvc_vpin_from_bars(
        [100.0 + 0.1 * i for i in range(12)],
        [100.0] * 12,
        symbol="MU",
        bucket_volume=100.0,
        window_buckets=10,
        min_buckets=5,
    )
    assert bvc.vpin_ready is True
    assert bvc.vpin is not None and 0.0 <= bvc.vpin <= 1.0
    assert bvc.signed_vpin_flow is not None and bvc.signed_vpin_flow > 0.0


# ---------------------------------------------------------------------------
# 4. Strict Zero-Lookahead / Prefix-Invariance Causal Proof
# ---------------------------------------------------------------------------


def test_strict_zero_lookahead_prefix_invariance_at_plus_1ns() -> None:
    """Appending future trades/quotes at as_of + 1ns MUST produce bit-identical outputs."""
    t_eval = T0_RTH + timedelta(seconds=65)
    trades, quotes = _build_calm_plus_ignition_stream(symbol="NVDA", base_price=120.0, t_end=t_eval)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    tdf_base = pl.DataFrame(
        [
            {
                "symbol": r["symbol"],
                "ts_ns": int((r["timestamp"] - epoch).total_seconds() * 1e9),
                "price": r["price"],
                "size": r["size"],
                "exchange": r["exchange"],
                "conditions": r["conditions"],
            }
            for r in trades
        ]
    )
    qdf_base = pl.DataFrame(
        [
            {
                "symbol": r["symbol"],
                "ts_ns": int((r["timestamp"] - epoch).total_seconds() * 1e9),
                "bid_price": r["bid_price"],
                "bid_size": r["bid_size"],
                "ask_price": r["ask_price"],
                "ask_size": r["ask_size"],
                "conditions": r["conditions"],
            }
            for r in quotes
        ]
    )
    eval_ns = int((t_eval - epoch).total_seconds() * 1e9)

    future_t = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "ts_ns": eval_ns + 1,
                "price": 50.0,
                "size": 999_999.0,
                "exchange": "Q",
                "conditions": "",
            },
            {
                "symbol": "NVDA",
                "ts_ns": eval_ns + 1_000_000_000,
                "price": 10.0,
                "size": 5_000_000.0,
                "exchange": "Q",
                "conditions": "",
            },
        ]
    )
    future_q = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "ts_ns": eval_ns + 1,
                "bid_price": 49.0,
                "bid_size": 1.0,
                "ask_price": 51.0,
                "ask_size": 999_999.0,
                "conditions": "",
            }
        ]
    )

    snap_clean = compute_subsecond_microstructure_snapshot(tdf_base, qdf_base, as_of_utc=t_eval)
    snap_with_future = compute_subsecond_microstructure_snapshot(
        pl.concat([tdf_base, future_t]),
        pl.concat([qdf_base, future_q]),
        as_of_utc=t_eval,
    )
    assert snap_clean["NVDA"].model_dump() == snap_with_future["NVDA"].model_dump()

    meta = {
        "NVDA": SymbolMetadata(
            symbol="NVDA", sector_code="XLK", daily_dollar_vol=500_000_000.0, daily_change_pct=1.8
        )
    }
    univ_clean = rank_subsecond_universe(snap_clean, as_of_utc=t_eval, metadata_by_symbol=meta)
    univ_future = rank_subsecond_universe(
        snap_with_future, as_of_utc=t_eval, metadata_by_symbol=meta
    )
    assert univ_clean.model_dump() == univ_future.model_dump()
    assert univ_clean.manifest_sha256 == univ_future.manifest_sha256


# ---------------------------------------------------------------------------
# 5. Turning-Point Early Ignition vs POST_INCENTIVE_CHASE_REJECT & MTF Non-Delay
# ---------------------------------------------------------------------------


def test_turning_point_early_ignition_and_mtf_non_delaying_invariance() -> None:
    """Genuine current-seconds turning point fires immediately and is invariant to MTF votes."""
    t_eval = T0_RTH + timedelta(seconds=65)
    trades, quotes = _build_calm_plus_ignition_stream(
        symbol="SOXL", base_price=40.0, side="LONG", t_end=t_eval, burst_trades=10, burst_size=250.0
    )
    snap = compute_subsecond_microstructure_snapshot(
        trades, quotes, as_of_utc=t_eval, default_vpin_bucket_volume=200.0
    )
    st_soxl = snap["SOXL"]
    assert st_soxl.rvol_5s is not None and st_soxl.rvol_5s >= 2.0
    assert st_soxl.rvol_5s_source == "CAUSAL_PRIOR_TRAILING"
    assert st_soxl.dollar_vol_5s >= 25_000.0

    variants = [
        None,
        {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
        {"1m": 1, "5m": 1, "15m": -1, "1h": -1, "1D": -1},
        {"1m": -1, "5m": -1, "15m": -1, "1h": -1, "1D": -1},
    ]
    results = []
    for mtf in variants:
        meta = SymbolMetadata(
            symbol="SOXL",
            sector_code="XLK",
            is_etf=True,
            liquidity_tier="SECTOR_ETF",
            daily_dollar_vol=400_000_000.0,
            daily_change_pct=1.2,
            mtf_votes=mtf,
        )
        results.append(evaluate_subsecond_ignition(st_soxl, meta=meta))

    expected_mtf_statuses = ["UNAVAILABLE", "CONFIRMED", "PARTIAL", "COUNTER_TREND_TURN"]
    for sig, exp_status in zip(results, expected_mtf_statuses, strict=True):
        assert sig.ignition_state == "EARLY_TURNING_POINT_IGNITION"
        assert sig.is_early_ignition is True
        assert sig.side == "LONG"
        assert sig.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
        assert sig.mtf_agreement.mtf_agreement_status == exp_status
        assert sig.mtf_agreement.delays_ignition is False
        assert sig.early_ignition_score == results[0].early_ignition_score
        assert sig.as_of_utc == results[0].as_of_utc
        assert sig.event_id == results[0].event_id


def test_post_incentive_chase_reject_modes_and_dec16_empirical_regressions() -> None:
    """Verify POST_INCENTIVE_CHASE_REJECT, streak dominance, quote-lag override & spread gates."""
    t_eval = T0_RTH + timedelta(seconds=65)
    trades, quotes = _build_calm_plus_ignition_stream(
        symbol="NVDA",
        base_price=120.0,
        side="LONG",
        t_end=t_eval,
        burst_trades=10,
        burst_size=250.0,
    )
    snap = compute_subsecond_microstructure_snapshot(
        trades, quotes, as_of_utc=t_eval, default_vpin_bucket_volume=200.0
    )
    st_nvda = snap["NVDA"]

    # (A) H128 +14% daily extension -> POST_INCENTIVE_CHASE_REJECT (even with 5/5 MTF)
    sig_h128 = evaluate_subsecond_ignition(
        st_nvda,
        meta=SymbolMetadata(
            symbol="NVDA",
            sector_code="XLK",
            daily_dollar_vol=600_000_000.0,
            daily_change_pct=14.5,
            mtf_votes={"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
        ),
    )
    assert sig_h128.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert sig_h128.is_early_ignition is False
    assert "H128_DAILY_EXTENSION_CEILING" in sig_h128.chase_reject_reasons

    # (B) NWGL-style +38% above VWAP with strong OFI -> unconditionally POST_INCENTIVE_CHASE_REJECT
    nwgl_t, nwgl_q = _build_calm_plus_ignition_stream(
        symbol="NWGL",
        base_price=3.00,
        side="LONG",
        t_end=t_eval,
        burst_trades=10,
        burst_size=1500.0,
        calm_size=200.0,
        spread_dollars=0.01,
        prior_drift_per_step=0.14,
        burst_step_dollars=0.01,
    )
    st_nwgl = compute_subsecond_microstructure_snapshot(
        nwgl_t, nwgl_q, as_of_utc=t_eval, default_vpin_bucket_volume=500.0
    )["NWGL"]
    sig_nwgl = evaluate_subsecond_ignition(
        st_nwgl,
        meta=SymbolMetadata(symbol="NWGL", daily_dollar_vol=5_000_000.0, daily_change_pct=18.0),
    )
    assert sig_nwgl.track == TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert sig_nwgl.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert (
        "VWAP_PCT_CHASE_EXTENSION" in sig_nwgl.chase_reject_reasons
        or "PRIOR_60S_ALREADY_EXTENDED" in sig_nwgl.chase_reject_reasons
    )

    # (C) PFE-style green-candle distribution trap (+60 bps move with negative imb and OFI)
    pfe_t = []
    pfe_q = []
    for sec in range(60, 15, -5):
        ts = t_eval - timedelta(seconds=sec)
        pfe_q.append(
            {
                "symbol": "PFE",
                "timestamp": ts - timedelta(milliseconds=50),
                "bid_price": 25.00,
                "bid_size": 500.0,
                "ask_price": 25.01,
                "ask_size": 500.0,
            }
        )
        pfe_t.append({"symbol": "PFE", "timestamp": ts, "price": 25.005, "size": 50.0})
    pfe_q.append(
        {
            "symbol": "PFE",
            "timestamp": t_eval - timedelta(seconds=10),
            "bid_price": 25.15,
            "bid_size": 300.0,
            "ask_price": 25.17,
            "ask_size": 400.0,
        }
    )
    pfe_t.append(
        {"symbol": "PFE", "timestamp": t_eval - timedelta(seconds=9), "price": 25.17, "size": 300.0}
    )
    for i in range(6):
        ts = t_eval - timedelta(milliseconds=4000 - i * 600)
        pfe_q.append(
            {
                "symbol": "PFE",
                "timestamp": ts - timedelta(milliseconds=20),
                "bid_price": 25.15,
                "bid_size": max(50.0, 300.0 - i * 40.0),
                "ask_price": 25.16,
                "ask_size": 500.0 + i * 100.0,
            }
        )
        pfe_t.append({"symbol": "PFE", "timestamp": ts, "price": 25.15, "size": 300.0})
    st_pfe = compute_subsecond_microstructure_snapshot(pfe_t, pfe_q, as_of_utc=t_eval)["PFE"]
    sig_pfe = evaluate_subsecond_ignition(
        st_pfe, meta=SymbolMetadata(symbol="PFE", sector_code="XLV", daily_dollar_vol=200_000_000.0)
    )
    assert sig_pfe.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert "OFI_PRICE_CLIMAX_DIVERGENCE" in sig_pfe.chase_reject_reasons

    # (D) CANG/AMD-style two-sided churn (dominant streak < 2 * opposing) -> NOT early ignition
    churn_t, churn_q = _build_calm_plus_ignition_stream(
        symbol="CANG",
        base_price=5.00,
        t_end=t_eval,
        burst_trades=10,
        burst_size=400.0,
        with_opposing_churn=True,
    )
    st_churn = compute_subsecond_microstructure_snapshot(churn_t, churn_q, as_of_utc=t_eval)["CANG"]
    sig_churn = evaluate_subsecond_ignition(
        st_churn, meta=SymbolMetadata(symbol="CANG", daily_dollar_vol=4_000_000.0)
    )
    assert sig_churn.ignition_state != "EARLY_TURNING_POINT_IGNITION"
    assert sig_churn.opposing_sweep_streak_5s > 0
    assert (
        sig_churn.streak_dominance_ratio_5s is not None
        and sig_churn.streak_dominance_ratio_5s < 2.0
    )

    # (E) JBL-style violent one-sided sweep (>=15 streaks, >=90% one-sided, slight quote lag)
    jbl_t, jbl_q = _build_calm_plus_ignition_stream(
        symbol="JBL",
        base_price=150.0,
        side="LONG",
        t_end=t_eval,
        burst_trades=18,
        burst_size=200.0,
        calm_size=30.0,
        quote_lag_ofi_negative=True,
    )
    st_jbl = compute_subsecond_microstructure_snapshot(
        jbl_t, jbl_q, as_of_utc=t_eval, default_vpin_bucket_volume=300.0
    )["JBL"]
    # Default config keeps quote-lag override fail-closed OFF (no hindsight-fitted defaults)
    default_cfg = SubSecondIgnitionConfig()
    assert default_cfg.track_1.enable_ofi_quote_lag_override is False
    assert default_cfg.track_1.allow_open_premarket_spread_scaling is False
    assert default_cfg.track_2.enable_ofi_quote_lag_override is False
    assert default_cfg.track_2.allow_open_premarket_spread_scaling is False
    jbl_meta = SymbolMetadata(
        symbol="JBL", sector_code="XLK", daily_dollar_vol=300_000_000.0, daily_change_pct=2.0
    )
    sig_jbl_default = evaluate_subsecond_ignition(st_jbl, meta=jbl_meta)
    assert sig_jbl_default.ofi_quote_lag_override_used is False
    assert sig_jbl_default.ignition_state == "NO_IGNITION_QUIET"

    opt_in_lag_cfg = SubSecondIgnitionConfig(
        track_1=default_cfg.track_1.model_copy(
            update={
                "enable_ofi_quote_lag_override": True,
                "ofi_quote_lag_min_one_sided_ratio": 0.90,
                "ofi_quote_lag_min_streak": 15,
                "ofi_quote_lag_min_dir_ofi": -0.15,
            }
        )
    )
    sig_jbl = evaluate_subsecond_ignition(st_jbl, meta=jbl_meta, config=opt_in_lag_cfg)
    assert sig_jbl.ofi_quote_lag_override_used is True
    assert sig_jbl.ignition_state == "EARLY_TURNING_POINT_IGNITION"

    # (F) Illiquid wide-spread CRTO-style rejected vs liquid premarket burst admitted
    t_pre = datetime(2026, 9, 15, 12, 30, 0, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    crto_t, crto_q = _build_calm_plus_ignition_stream(
        symbol="CRTO",
        base_price=30.0,
        t_end=t_pre,
        burst_trades=5,
        burst_size=50.0,
        spread_dollars=0.60,
    )
    st_crto = compute_subsecond_microstructure_snapshot(crto_t, crto_q, as_of_utc=t_pre)["CRTO"]
    sig_crto = evaluate_subsecond_ignition(
        st_crto,
        meta=SymbolMetadata(symbol="CRTO", sector_code="XLC", daily_dollar_vol=30_000_000.0),
    )
    assert sig_crto.ignition_state == "QUOTE_INTEGRITY_REJECT"
    assert "SPREAD_EXCEEDS_TRACK_CAP" in sig_crto.gate_reject_reasons

    # (G) Short eligibility fail-closed on SSR / non-shortable / HTB
    sh_t, sh_q = _build_calm_plus_ignition_stream(
        symbol="AMD",
        base_price=150.0,
        side="SHORT",
        t_end=t_eval,
        burst_trades=10,
        burst_size=250.0,
    )
    st_sh = compute_subsecond_microstructure_snapshot(
        sh_t, sh_q, as_of_utc=t_eval, default_vpin_bucket_volume=200.0
    )["AMD"]
    sig_ssr = evaluate_subsecond_ignition(
        st_sh,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            daily_dollar_vol=500_000_000.0,
            ssr_active=True,
            shortable=True,
            easy_to_borrow=True,
        ),
    )
    assert sig_ssr.ignition_state == "SHORT_ELIGIBILITY_REJECT"
    assert "SHORT_REG_SHO_RULE201_SSR_ACTIVE" in sig_ssr.gate_reject_reasons


def test_session_aware_spread_tolerance_climax_wick_short_ignition_and_vpin_precedence() -> None:
    """Verify premarket burst spread tolerance, climax band, SHORT ignition & quote precedence."""
    # Premarket wide-spread burst (80bp > 50bp Track-2 cap) rejected by default, admitted only
    # when caller opts into explicit OOS-validated premarket spread scaling bounds.
    t_pre = datetime(2026, 9, 15, 12, 30, 0, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    liq_t, liq_q = _build_calm_plus_ignition_stream(
        symbol="MU",
        base_price=100.0,
        side="LONG",
        t_end=t_pre,
        burst_trades=22,
        burst_size=100.0,
        calm_size=20.0,
        spread_dollars=0.80,  # ~80 bps (>18bp T1 cap -> Track 2, >50bp default T2 cap)
        burst_step_dollars=0.01,
    )
    st_mu = compute_subsecond_microstructure_snapshot(
        liq_t, liq_q, as_of_utc=t_pre, default_vpin_bucket_volume=300.0
    )["MU"]
    mu_meta = SymbolMetadata(
        symbol="MU",
        sector_code="XLK",
        daily_dollar_vol=400_000_000.0,
        daily_change_pct=1.5,
    )
    sig_mu_default = evaluate_subsecond_ignition(st_mu, meta=mu_meta)
    assert sig_mu_default.track == TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert sig_mu_default.ignition_state == "QUOTE_INTEGRITY_REJECT"
    assert "SPREAD_EXCEEDS_TRACK_CAP" in sig_mu_default.gate_reject_reasons

    base_cfg = SubSecondIgnitionConfig()
    pre_burst_cfg = SubSecondIgnitionConfig(
        track_2=base_cfg.track_2.model_copy(
            update={
                "allow_open_premarket_spread_scaling": True,
                "open_premarket_spread_mult": 2.0,
                "open_premarket_burst_min_trades_5s": 20,
                "open_premarket_burst_min_dollar_vol_5s": 100_000.0,
            }
        )
    )
    sig_mu = evaluate_subsecond_ignition(st_mu, meta=mu_meta, config=pre_burst_cfg)
    assert sig_mu.ignition_state == "EARLY_TURNING_POINT_IGNITION"
    assert sig_mu.lossless_profile is not None
    assert sig_mu.lossless_profile.order_mode == "STOP_LIMIT"
    assert sig_mu.lossless_profile.stop_limit_collar_bps == Decimal("35")

    # Bidirectional SHORT early turning-point ignition with clean ETB/non-SSR metadata
    t_eval = T0_RTH + timedelta(seconds=65)
    sh_t, sh_q = _build_calm_plus_ignition_stream(
        symbol="AMD",
        base_price=150.0,
        side="SHORT",
        t_end=t_eval,
        burst_trades=10,
        burst_size=250.0,
    )
    st_sh = compute_subsecond_microstructure_snapshot(
        sh_t, sh_q, as_of_utc=t_eval, default_vpin_bucket_volume=200.0
    )["AMD"]
    sig_sh = evaluate_subsecond_ignition(
        st_sh,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            daily_dollar_vol=500_000_000.0,
            daily_change_pct=-1.0,
            shortable=True,
            easy_to_borrow=True,
            ssr_active=False,
        ),
    )
    assert sig_sh.ignition_state == "EARLY_TURNING_POINT_IGNITION"
    assert sig_sh.side == "SHORT"
    assert sig_sh.lossless_profile is not None
    assert sig_sh.lossless_profile.stop_price > sig_sh.lossless_profile.entry_ref_price

    # H128_CLIMAX_EXHAUSTION_BAND forces POST_INCENTIVE_CHASE_REJECT
    sig_climax = evaluate_subsecond_ignition(
        st_sh,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            daily_dollar_vol=500_000_000.0,
            h128_advisory_band="CLIMAX_CHASE_EXHAUSTION",
        ),
    )
    assert sig_climax.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert "H128_CLIMAX_EXHAUSTION_BAND" in sig_climax.chase_reject_reasons

    # VWAP sigma chase needs >=1.0% T1 distance; >=6% rejects unconditionally
    st_sigma_chase = st_sh.model_copy(update={"vwap_dist_sigma": -2.2, "vwap_dist_bps": -150.0})
    sig_sigma_chase = evaluate_subsecond_ignition(
        st_sigma_chase,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            daily_dollar_vol=500_000_000.0,
            shortable=True,
            easy_to_borrow=True,
            ssr_active=False,
        ),
    )
    assert sig_sigma_chase.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert "VWAP_SIGMA_CHASE_EXTENSION" in sig_sigma_chase.chase_reject_reasons

    st_pct_chase = st_sh.model_copy(update={"vwap_dist_sigma": -0.8, "vwap_dist_bps": -650.0})
    pct_cap_cfg = SubSecondIgnitionConfig(
        track_1=base_cfg.track_1.model_copy(update={"chase_max_vwap_dist_pct": 6.0})
    )
    sig_pct_chase = evaluate_subsecond_ignition(
        st_pct_chase,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            daily_dollar_vol=500_000_000.0,
            shortable=True,
            easy_to_borrow=True,
            ssr_active=False,
        ),
        config=pct_cap_cfg,
    )
    assert sig_pct_chase.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert "VWAP_PCT_CHASE_EXTENSION" in sig_pct_chase.chase_reject_reasons

    # Precedence regression: wide spread + unaligned VPIN MUST still yield QUOTE_INTEGRITY_REJECT
    bad_q_state = st_sh.model_copy(
        update={
            "spread_bps": 120.0,
            "vpin": st_sh.vpin.model_copy(
                update={"vpin_ready": True, "vpin": 0.50, "signed_vpin_flow": 0.50}
            ),
        }
    )
    sig_prec = evaluate_subsecond_ignition(
        bad_q_state,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            explicit_track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            daily_dollar_vol=500_000_000.0,
        ),
    )
    assert sig_prec.ignition_state == "QUOTE_INTEGRITY_REJECT"
    assert "SPREAD_EXCEEDS_TRACK_CAP" in sig_prec.gate_reject_reasons


# ---------------------------------------------------------------------------
# 6. Cross-Universe Track 1 vs Track 2 Ranking, XS Parity & Lossless Profiles
# ---------------------------------------------------------------------------


def test_cross_universe_track1_track2_separation_xs_parity_and_lossless_routing() -> None:
    """Verify full-universe Track 1/2 separation, Polars/DuckDB XS parity, and Rule-612 routing."""
    t_eval = T0_RTH + timedelta(seconds=65)
    t1_t, t1_q = _build_calm_plus_ignition_stream(
        symbol="NVDA",
        base_price=130.0,
        side="LONG",
        t_end=t_eval,
        burst_trades=10,
        burst_size=250.0,
    )
    t1_mid_t, t1_mid_q = _build_calm_plus_ignition_stream(
        symbol="MRNA", base_price=45.0, side="LONG", t_end=t_eval, burst_trades=8, burst_size=200.0
    )
    t2_t, t2_q = _build_calm_plus_ignition_stream(
        symbol="SKIL",
        base_price=4.50,
        side="LONG",
        t_end=t_eval,
        burst_trades=10,
        burst_size=1200.0,
        spread_dollars=0.01,
    )
    all_t = t1_t + t1_mid_t + t2_t
    all_q = t1_q + t1_mid_q + t2_q

    states = compute_subsecond_microstructure_snapshot(
        all_t, all_q, as_of_utc=t_eval, default_vpin_bucket_volume=250.0
    )
    metas = {
        "NVDA": SymbolMetadata(
            symbol="NVDA",
            sector_code="XLK",
            liquidity_tier="FLAGSHIP_LIQUID",
            daily_dollar_vol=1_000_000_000.0,
            daily_change_pct=1.5,
        ),
        "MRNA": SymbolMetadata(
            symbol="MRNA",
            sector_code="XLV",
            liquidity_tier="MID_CAP_LIQUID",
            daily_dollar_vol=40_000_000.0,
            daily_change_pct=2.0,
        ),
        "SKIL": SymbolMetadata(
            symbol="SKIL",
            sector_code="XLI",
            liquidity_tier="SMALL_CAP",
            daily_dollar_vol=3_000_000.0,
            daily_change_pct=4.5,
        ),
    }

    # Verify adverse_selection_watch demotes to Track 2 / TIER_3
    trk_adv, tid_adv, tier_adv, _ = classify_symbol_track_and_tier(
        states["NVDA"],
        SymbolMetadata(
            symbol="NVDA",
            daily_dollar_vol=1_000_000_000.0,
            adverse_selection_watch=True,
        ),
    )
    assert trk_adv == TRACK_2_SMALL_CAP_EARLY_EXTREME and tid_adv == 2
    assert tier_adv == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    univ = rank_subsecond_universe(states, as_of_utc=t_eval, metadata_by_symbol=metas)
    assert univ.universe_count == 3
    assert univ.track_1_count == 2
    assert univ.track_2_count == 1
    assert {s.symbol for s in univ.track_1_rankings} == {"NVDA", "MRNA"}
    assert {s.symbol for s in univ.track_2_rankings} == {"SKIL"}
    assert verify_manifest_sha256(univ.model_dump(mode="json")) is True

    tampered = univ.model_dump(mode="json")
    tampered["track_1_count"] = 999
    assert verify_manifest_sha256(tampered) is False

    nvda_sig = next(s for s in univ.track_1_rankings if s.symbol == "NVDA")
    mrna_sig = next(s for s in univ.track_1_rankings if s.symbol == "MRNA")
    skil_sig = univ.track_2_rankings[0]
    assert nvda_sig.lossless_profile is not None
    assert nvda_sig.lossless_profile.profile_id == "TRACK1_TIER1_TECH_FLAGSHIP_LOSSLESS"
    assert nvda_sig.lossless_profile.r_lock_preset_name == "default_tight"
    assert nvda_sig.lossless_profile.order_mode == "STOP_MARKET"
    assert mrna_sig.lossless_profile is not None
    assert mrna_sig.lossless_profile.profile_id == "TRACK1_TIER2_MID_LIQUID_LOSSLESS"
    assert skil_sig.lossless_profile is not None
    assert skil_sig.lossless_profile.profile_id == "TRACK2_TIER3_SMALLCAP_EXTREME_LOSSLESS"
    assert skil_sig.lossless_profile.r_lock_preset_name == "breathing_compound"
    assert skil_sig.lossless_profile.max_qty_cap == 1

    # Direct W30 & W32 row converter sanity checks
    w30_rec = to_w30_staged_preset_record(nvda_sig)
    assert w30_rec["order_eligible"] is False and w30_rec["semi_auto_confirmed"] is False
    w30_payload = build_w30_staged_presets_payload([nvda_sig], updated_at_utc=t_eval)
    assert verify_manifest_sha256(w30_payload) is True
    w32_ev = to_w32_canonical_event_row(nvda_sig, data_origin="PREWALL_SIP_PIT")
    w32_q = to_w32_entry_quote_row(nvda_sig, states["NVDA"], meta=metas["NVDA"])
    assert w32_ev["track"] == 1 and w32_q["quote_book_state"] == "TWO_SIDED_VALID"
    assert w32_q["mid"] is not None and w32_q["bid"] is not None and w32_q["ask"] is not None
    assert w32_q["mid"] == ((w32_q["bid"] + w32_q["ask"]) / Decimal("2")).quantize(
        Decimal("0.000001")
    )

    # Polars vs DuckDB exact XS percentile rank parity (< 1e-9)
    xs_in = pl.DataFrame(
        [
            {
                "symbol": s.symbol,
                "abs_return_5s_bps": abs(s.return_5s_bps or 0.0),
                "rvol_5s_filled": s.rvol_5s or 0.0,
                "abs_ofi_norm_5s": abs(s.ofi_norm_5s),
                "early_ignition_score": s.early_ignition_score,
            }
            for s in (*univ.track_1_rankings, *univ.track_2_rankings)
        ]
    )
    xs_pl = compute_universe_xs_ranks_polars(xs_in)
    xs_db = _duckdb_xs_ranks_oracle(xs_in)
    xs_cols = (
        "xs_pct_rank_5s_return",
        "xs_pct_rank_rvol_5s",
        "xs_pct_rank_abs_ofi_5s",
        "xs_pct_rank_ignition_score",
    )
    for col in xs_cols:
        for a, b in zip(
            xs_pl.get_column(col).to_list(), xs_db.get_column(col).to_list(), strict=True
        ):
            assert abs(float(a) - float(b)) < 1e-9

    pre_t1 = route_symbol_tiered_lossless_profile(
        entry_price=Decimal("100.00"),
        side="LONG",
        track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        session="PRE_MARKET",
    )
    assert pre_t1.order_mode == "STOP_LIMIT"
    assert pre_t1.stop_limit_collar_bps == Decimal("35")
    assert (
        pre_t1.collared_stop_limit_price is not None
        and pre_t1.collared_stop_limit_price < pre_t1.stop_price
    )

    on_t2 = route_symbol_tiered_lossless_profile(
        entry_price=Decimal("0.7500"),
        side="LONG",
        track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
        symbol_quality_tier="TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
        session="OVERNIGHT",
    )
    assert on_t2.venue_profile == "IBKR_PAPER_4002"
    assert on_t2.order_mode == "STOP_LIMIT"
    assert on_t2.initial_stop_cap_pct <= Decimal("0.0100")
    assert on_t2.stop_limit_collar_bps == Decimal("50")
    assert on_t2.stop_price.as_tuple().exponent == -4

    with pytest.raises(IgnitionSafetyError):
        route_symbol_tiered_lossless_profile(
            entry_price=Decimal("50.00"),
            side="LONG",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
            session="CLOSED",
        )


# ---------------------------------------------------------------------------
# 7. Historical SIP/Parquet Replay, Alpaca Client & Wave 30/32 Compounding Hook
# ---------------------------------------------------------------------------


def test_parquet_replay_w30_w32_compounding_hook_and_tuning_floor(tmp_path: Path) -> None:
    """Verify Parquet replay -> W30 JSON -> W32 DuckDB + Parquet mirror + mature_n >= 30 floor."""
    t_end = T0_RTH + timedelta(seconds=65)
    trades, quotes = _build_calm_plus_ignition_stream(
        symbol="NVDA", base_price=125.0, side="LONG", t_end=t_end, burst_trades=10, burst_size=250.0
    )
    trades_pq = tmp_path / "sip_trades.parquet"
    quotes_pq = tmp_path / "sip_quotes.parquet"
    pl.DataFrame(trades).write_parquet(trades_pq)
    pl.DataFrame(quotes).write_parquet(quotes_pq)

    metas = {
        "NVDA": SymbolMetadata(
            symbol="NVDA",
            as_of_utc=T0_RTH,
            sector_code="XLK",
            liquidity_tier="FLAGSHIP_LIQUID",
            daily_dollar_vol=800_000_000.0,
            daily_change_pct=1.4,
            natr_pct=0.022,
            shortable=True,
            easy_to_borrow=True,
            ssr_active=False,
        )
    }

    replay = replay_sip_parquet_to_ignition(
        trades=trades_pq,
        quotes=quotes_pq,
        start_utc=T0_RTH + timedelta(seconds=55),
        end_utc=t_end,
        step_sec=5,
        cooldown_sec=15,
        metadata_by_symbol=metas,
        default_vpin_bucket_volume=200.0,
    )
    assert replay.data_origin == "PREWALL_SIP_PIT"
    assert replay.steps_evaluated >= 3
    assert len(replay.fired_early_ignitions) >= 1
    assert verify_manifest_sha256(replay.model_dump(mode="json")) is True

    # Mixed trades=Path + quotes=DataFrame replay produces identical result
    replay_mixed = replay_sip_parquet_to_ignition(
        trades=trades_pq,
        quotes=pl.DataFrame(quotes),
        start_utc=T0_RTH + timedelta(seconds=55),
        end_utc=t_end,
        step_sec=5,
        cooldown_sec=15,
        metadata_by_symbol=metas,
        default_vpin_bucket_volume=200.0,
    )
    assert replay_mixed.manifest_sha256 == replay.manifest_sha256

    # Wave 30 staged_tv_presets JSON emission & atomic write
    w30_path = tmp_path / "staged_tv_presets.json"
    write_w30_staged_presets_atomic(
        replay.fired_early_ignitions, out_path=w30_path, updated_at_utc=t_end
    )
    w30_doc = json.loads(w30_path.read_text(encoding="utf-8"))
    assert verify_manifest_sha256(w30_doc) is True
    assert w30_doc["paper_only"] is True
    assert w30_doc["live_execution_enabled"] is False
    assert w30_doc["order_eligible"] is False
    assert w30_doc["semi_auto_confirmed"] is False
    assert len(w30_doc["presets"]) == len(replay.fired_early_ignitions)
    p0 = w30_doc["presets"][0]
    assert Decimal(p0["stop_price"]) < Decimal(p0["trigger_price"])
    assert p0["opportunity_track"] == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert p0["qty"] == 1
    assert p0["natr_pct"] == "0.0220"

    # Wave 32 DuckDB persistence + atomic Parquet mirror + SQL holdout CHECK enforcement
    sig0 = replay.fired_early_ignitions[0]
    st_at_fire = compute_subsecond_microstructure_snapshot(
        pl.read_parquet(trades_pq),
        pl.read_parquet(quotes_pq),
        as_of_utc=sig0.as_of_utc,
        default_vpin_bucket_volume=200.0,
    )["NVDA"]
    db_path = tmp_path / "w35_compounding.duckdb"
    with SubSecondCompoundingHook(db_path) as hook:
        hook.record_signal(sig0, st_at_fire, data_origin=replay.data_origin, meta=metas["NVDA"])
        hook.record_signal(sig0, st_at_fire, data_origin=replay.data_origin, meta=metas["NVDA"])
        mirrors = hook.mirror_to_parquet(tmp_path / "parquet_mirrors")

    assert pl.read_parquet(mirrors["alert_events_canonical"]).height == 1
    assert pl.read_parquet(mirrors["alert_entry_sip_quotes"]).height == 1
    assert pl.read_parquet(mirrors["subsecond_ignition_telemetry"]).height == 1

    # DuckDB SQL CHECK constraint blocks raw sealed-holdout insert (both UTC & ET)
    con = duckdb.connect(str(db_path))
    try:
        with pytest.raises(duckdb.ConstraintException):
            con.execute(
                """
                INSERT INTO alert_events_canonical (
                    event_id, source, symbol, side, track, fired_at_utc, session, data_origin
                ) VALUES (
                    'deadbeef', 'test', 'NVDA', 'LONG', 1,
                    TIMESTAMPTZ '2026-10-05 14:30:00+00', 'RTH', 'PREWALL_SIP_PIT'
                )
                """
            )
    finally:
        con.close()

    # Compounding tuning feedback honors mature_n >= 30 statistical floor across all branches
    fired_t = t_end - timedelta(minutes=10)
    matured_t = t_end - timedelta(minutes=1)
    immature_outcomes = [
        GradedPostAlertOutcome(
            event_id=f"ev_{i}",
            symbol="NVDA",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            fired_at_utc=fired_t,
            matured_at_utc=matured_t,
            classification="TRUE_EARLY_META_TREND",
            net_return_bps=120.0,
        )
        for i in range(29)
    ] + [
        GradedPostAlertOutcome(
            event_id="pending_1",
            symbol="NVDA",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            fired_at_utc=fired_t,
            classification="PENDING_OUTCOME",
        )
    ]
    fb_immature = build_compounding_tuning_feedback(immature_outcomes, generated_at_utc=t_end)
    t1_imm = fb_immature.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_imm.mature_n == 29 and t1_imm.pending_n == 1
    assert t1_imm.statistically_ready is False
    assert t1_imm.recommended_action == "HOLD_INSUFFICIENT_SAMPLE"
    assert verify_manifest_sha256(fb_immature.model_dump(mode="json")) is True

    mature_outcomes = (
        [
            GradedPostAlertOutcome(
                event_id=f"ok_{i}",
                symbol="NVDA",
                track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                fired_at_utc=fired_t,
                matured_at_utc=matured_t,
                classification="TRUE_EARLY_META_TREND" if i < 24 else "FALSE_ALARM_NOISE",
                net_return_bps=110.0 if i < 24 else -30.0,
            )
            for i in range(30)
        ]
        + [
            GradedPostAlertOutcome(
                event_id=f"ch_{i}",
                symbol="SKIL",
                track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
                fired_at_utc=fired_t,
                matured_at_utc=matured_t,
                classification="POST_INCENTIVE_CHASE_TRAP" if i < 10 else "TRUE_EARLY_META_TREND",
                net_return_bps=-80.0 if i < 10 else 150.0,
            )
            for i in range(30)
        ]
        + [
            GradedPostAlertOutcome(
                event_id="cf_1",
                symbol="NWGL",
                track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
                fired_at_utc=fired_t,
                matured_at_utc=matured_t,
                classification="POST_INCENTIVE_CHASE_TRAP",
                ignition_state="POST_INCENTIVE_CHASE_REJECT",
            )
        ]
    )
    fb_mature = build_compounding_tuning_feedback(mature_outcomes, generated_at_utc=t_end)
    assert fb_mature.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].recommended_action == (
        "KEEP_CALIBRATED_BASELINE"
    )
    t2_fb = fb_mature.by_track[TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert t2_fb.statistically_ready is True
    assert t2_fb.recommended_action == "TIGHTEN_ANTI_CHASE_CEILING"
    assert t2_fb.chase_rejected_counterfactual_count == 1

    # False-alarm heavy cohort -> RAISE_ONE_SIDED_FLOW_FLOOR
    fa_heavy = [
        GradedPostAlertOutcome(
            event_id=f"fa_{i}",
            symbol="MRNA",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            fired_at_utc=fired_t,
            matured_at_utc=matured_t,
            classification="FALSE_ALARM_NOISE" if i < 15 else "TRUE_EARLY_META_TREND",
            net_return_bps=-25.0 if i < 15 else 60.0,
        )
        for i in range(30)
    ]
    fb_fa = build_compounding_tuning_feedback(fa_heavy, generated_at_utc=t_end)
    assert fb_fa.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].recommended_action == (
        "RAISE_ONE_SIDED_FLOW_FLOOR"
    )

    with pytest.raises(IgnitionSafetyError):
        build_compounding_tuning_feedback(mature_outcomes, generated_at_utc=t_end, min_mature_n=10)


def test_alpaca_py_client_ingestion_and_24x5_boats_sip_feed_plan() -> None:
    """Verify official alpaca-py Trade/Quote model ingestion & ADR-0053 BOATS/SIP schedule."""
    dt_boats = datetime(2026, 12, 8, 1, 30, 0, tzinfo=UTC)  # Mon 20:30 EST
    dt_sip_on = datetime(2026, 12, 8, 2, 30, 0, tzinfo=UTC)  # Mon 21:30 EST
    sess_b, feeds_b = select_alpaca_sip_feed_plan(dt_boats)
    sess_s, feeds_s = select_alpaca_sip_feed_plan(dt_sip_on)
    assert sess_b == "OVERNIGHT" and feeds_b == (DataFeed.BOATS,)
    assert sess_s == "OVERNIGHT" and feeds_s == (DataFeed.SIP, DataFeed.BOATS)

    class _StubAlpacaClient:
        def get_stock_trades(self, req: Any) -> dict[str, list[Trade]]:
            return {
                "NVDA": [
                    Trade(
                        "NVDA",
                        {
                            "t": (T0_RTH + timedelta(seconds=1)).isoformat(),
                            "x": "Q",
                            "p": 120.02,
                            "s": 100,
                            "i": 1,
                            "c": ["F"],
                            "z": "C",
                        },
                    )
                ]
            }

        def get_stock_quotes(self, req: Any) -> dict[str, list[Quote]]:
            return {
                "NVDA": [
                    Quote(
                        "NVDA",
                        {
                            "t": T0_RTH.isoformat(),
                            "bp": 120.00,
                            "bs": 300,
                            "bx": "Q",
                            "ap": 120.02,
                            "as": 200,
                            "ax": "Q",
                            "c": ["R"],
                            "z": "C",
                        },
                    )
                ]
            }

    tdf, qdf = fetch_alpaca_sip_trades_and_quotes(
        _StubAlpacaClient(),
        ["NVDA"],
        start_utc=T0_RTH,
        end_utc=T0_RTH + timedelta(seconds=5),
    )
    assert tdf.height == 1 and qdf.height == 1
    classified = classify_lee_ready_polars(tdf, qdf)
    assert classified.get_column("aggressor_side")[0] == 1
    assert classified.get_column("is_iso_sweep")[0] is True


# ---------------------------------------------------------------------------
# 8. Fail-Closed Safety Locks, Sealed Holdout, Malformed Inputs & Risk Kernel
# ---------------------------------------------------------------------------


def test_sealed_holdout_malformed_inputs_and_risk_kernel_immutability(tmp_path: Path) -> None:
    """Verify sealed-holdout blocking (UTC+ET), malformed input rejection & risk.py SHA-256."""
    assert verify_risk_kernel_sha256() == EXPECTED_RISK_KERNEL_SHA256

    fake_risk = tmp_path / "risk.py"
    fake_risk.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RiskKernelImmutabilityError):
        verify_risk_kernel_sha256(fake_risk)

    # Sealed holdout timestamps: inside UTC AND ET-only spill (2026-10-16T02:00Z = Oct 15 22:00 ET)
    for bad_ts in (
        datetime(2026, 10, 2, 0, 0, 1, tzinfo=UTC),
        datetime(2026, 10, 15, 14, 0, 0, tzinfo=UTC),
        datetime(2026, 10, 16, 2, 0, 0, tzinfo=UTC),
    ):
        with pytest.raises(SealedHoldoutViolationError):
            compute_subsecond_microstructure_snapshot(
                [{"symbol": "NVDA", "timestamp": bad_ts, "price": 100.0, "size": 10.0}],
                [],
                as_of_utc=bad_ts,
            )

    # Malformed naive timestamp, non-finite price, negative size fail closed
    with pytest.raises(MicrostructureCausalError):
        compute_subsecond_microstructure_snapshot(
            [
                {
                    "symbol": "NVDA",
                    "timestamp": datetime(2026, 9, 15, 14, 0, 0),
                    "price": 100.0,
                    "size": 10.0,
                }
            ],
            [],
            as_of_utc=T0_RTH,
        )
    with pytest.raises(MicrostructureCausalError):
        compute_subsecond_microstructure_snapshot(
            [{"symbol": "NVDA", "timestamp": T0_RTH, "price": float("nan"), "size": 10.0}],
            [],
            as_of_utc=T0_RTH,
        )
    with pytest.raises(MicrostructureCausalError):
        compute_subsecond_microstructure_snapshot(
            [{"symbol": "NVDA", "timestamp": T0_RTH, "price": 100.0, "size": -5.0}],
            [],
            as_of_utc=T0_RTH,
        )

    # Prior-ToD rvol_5s baseline vs no-prior-baseline fail-closed behavior
    st_no_prior = compute_subsecond_microstructure_snapshot(
        [{"symbol": "NVDA", "timestamp": T0_RTH, "price": 100.0, "size": 100.0}],
        [],
        as_of_utc=T0_RTH,
    )["NVDA"]
    assert st_no_prior.rvol_5s is None
    assert st_no_prior.rvol_5s_source == "NO_PRIOR_BASELINE"

    st_tod = compute_subsecond_microstructure_snapshot(
        [{"symbol": "NVDA", "timestamp": T0_RTH, "price": 100.0, "size": 250.0}],
        [],
        as_of_utc=T0_RTH,
        expected_5s_volume_by_symbol={"NVDA": 50.0},
    )["NVDA"]
    assert st_tod.rvol_5s == pytest.approx(5.0)
    assert st_tod.rvol_5s_source == "PRIOR_TOD_BASELINE"

    # Future state timestamp relative to universe as_of_utc fails closed
    with pytest.raises(MicrostructureCausalError):
        rank_subsecond_universe({"NVDA": st_tod}, as_of_utc=T0_RTH - timedelta(seconds=1))

    # Hard immutable safety locks on Pydantic contracts cannot be overridden
    assert PAPER_ONLY is True
    assert LIVE_EXECUTION_ENABLED is False
    assert ORDER_ELIGIBLE is False
    assert SEMI_AUTO_CONFIRMED is False
    assert MAC_BROKER_PORTS == 0
    with pytest.raises(ValidationError):
        SubSecondIgnitionConfig.model_validate({"order_eligible": True})
    with pytest.raises(ValidationError):
        SubSecondIgnitionConfig.model_validate({"live_execution_enabled": True})
    with pytest.raises(ValidationError):
        SubSecondIgnitionConfig.model_validate({"semi_auto_confirmed": True})


# ---------------------------------------------------------------------------
# 9. Hypothesis Property-Based Tests (Causality, OFI Parity, VPIN, Rule-612)
# ---------------------------------------------------------------------------


@settings(max_examples=35, deadline=None)
@given(
    prices=st.lists(
        st.floats(min_value=5.0, max_value=200.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=25,
    ),
    spreads=st.lists(
        st.floats(min_value=0.01, max_value=0.50, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=25,
    ),
    bid_sizes=st.lists(
        st.floats(min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=25,
    ),
    ask_sizes=st.lists(
        st.floats(min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=25,
    ),
)
def test_property_cks_ofi_polars_duckdb_parity_and_boundedness(
    prices: list[float],
    spreads: list[float],
    bid_sizes: list[float],
    ask_sizes: list[float],
) -> None:
    """Property: Polars and DuckDB CKS OFI agree to < 1e-9 and |OFI| <= abs_flow everywhere."""
    n = min(len(prices), len(spreads), len(bid_sizes), len(ask_sizes))
    quotes = [
        {
            "symbol": "PROP",
            "timestamp": T0_RTH + timedelta(milliseconds=100 * i),
            "bid_price": round(prices[i], 4),
            "bid_size": round(bid_sizes[i], 2),
            "ask_price": round(prices[i] + spreads[i], 4),
            "ask_size": round(ask_sizes[i], 2),
        }
        for i in range(n)
    ]
    df_pl = compute_cks_ofi_polars(quotes)
    df_db = _duckdb_cks_ofi_oracle(quotes)
    for a, b in zip(
        df_pl.get_column("ofi_event").to_list(),
        df_db.get_column("ofi_event").to_list(),
        strict=True,
    ):
        assert abs(float(a) - float(b)) < 1e-9
    for ev, abs_f in zip(
        df_pl.get_column("ofi_event").to_list(),
        df_pl.get_column("ofi_abs_flow").to_list(),
        strict=True,
    ):
        assert abs(float(ev)) <= float(abs_f) + 1e-9


@settings(max_examples=35, deadline=None)
@given(
    prefix_n=st.integers(min_value=2, max_value=12),
    suffix_n=st.integers(min_value=1, max_value=8),
    seed_prices=st.lists(
        st.floats(min_value=10.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=20,
    ),
    seed_sizes=st.lists(
        st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=20,
    ),
)
def test_property_lee_ready_and_vpin_strict_prefix_invariance(
    prefix_n: int,
    suffix_n: int,
    seed_prices: list[float],
    seed_sizes: list[float],
) -> None:
    """Property: appending future trades/quotes NEVER alters prior Lee-Ready or VPIN outputs."""
    total = prefix_n + suffix_n
    quotes = [
        {
            "symbol": "CAUSAL",
            "timestamp": T0_RTH + timedelta(milliseconds=200 * i),
            "bid_price": round(seed_prices[i] - 0.02, 4),
            "bid_size": 200.0,
            "ask_price": round(seed_prices[i] + 0.02, 4),
            "ask_size": 200.0,
        }
        for i in range(total)
    ]
    trades = [
        {
            "symbol": "CAUSAL",
            "timestamp": T0_RTH + timedelta(milliseconds=200 * i + 50),
            "price": round(
                seed_prices[i] + (0.02 if i % 3 == 0 else (-0.02 if i % 3 == 1 else 0.0)), 4
            ),
            "size": round(seed_sizes[i], 2),
        }
        for i in range(total)
    ]

    res_prefix = classify_lee_ready_polars(trades[:prefix_n], quotes[:prefix_n])
    res_full = classify_lee_ready_polars(trades, quotes).head(prefix_n)
    for col in ("aggressor_side", "lee_ready_method", "quote_book_state", "signed_sweep_streak"):
        assert res_prefix.get_column(col).to_list() == res_full.get_column(col).to_list()

    vpin = compute_vpin_from_classified_trades(
        res_full, symbol="CAUSAL", bucket_volume=50.0, window_buckets=5, min_buckets=1
    )
    if vpin.vpin_ready and vpin.vpin is not None and vpin.signed_vpin_flow is not None:
        assert 0.0 <= vpin.vpin <= 1.0
        assert abs(vpin.signed_vpin_flow) <= vpin.vpin + 1e-12


@settings(max_examples=40, deadline=None)
@given(
    entry_cents=st.integers(min_value=25, max_value=50_000),
    side=st.sampled_from(["LONG", "SHORT"]),
    track=st.sampled_from([TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME]),
    session=st.sampled_from(["RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"]),
)
def test_property_lossless_profile_rule612_and_200bp_hard_cap(
    entry_cents: int,
    side: AlertSide,
    track: TrackName,
    session: str,
) -> None:
    """Property: routed lossless profiles ALWAYS satisfy risk.py Rule-612 & <= 2.00% hard cap."""
    entry = Decimal(entry_cents) / Decimal("100")
    tier: SymbolQualityTier = (
        "TIER_1_MEGA_FLAGSHIP_LIQUID"
        if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
        else "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    )
    prof = route_symbol_tiered_lossless_profile(
        entry_price=entry,
        side=side,
        track=track,
        symbol_quality_tier=tier,
        session=session,
    )
    assert isinstance(prof, LosslessStrategyProfile)
    assert prof.paper_only is True
    assert prof.live_execution_enabled is False
    assert prof.order_eligible is False
    assert prof.semi_auto_confirmed is False
    assert prof.max_qty_cap == 1
    loss_pct = abs(prof.entry_ref_price - prof.stop_price) / prof.entry_ref_price
    assert loss_pct <= _risk.MAX_STOP_LOSS_PCT
    if side == "LONG":
        assert prof.stop_price < prof.entry_ref_price
    else:
        assert prof.stop_price > prof.entry_ref_price
    tick = _risk.tick_size_for(prof.stop_price)
    assert (prof.stop_price % tick) == Decimal("0")


# ---------------------------------------------------------------------------
# 10. Round-1 Audit Regression Suite (P1-1..P1-8 & P2 Hardening)
# ---------------------------------------------------------------------------


def test_p1_1_zero_dec16_hindsight_defaults_symmetric_h128_and_vpin_no_inflation() -> None:
    """P1-1: Verify zero #12 Dec-16 hindsight defaults, symmetric H128 ceiling & zero VPIN bias."""
    cfg = SubSecondIgnitionConfig()
    assert cfg.require_vpin_alignment_when_ready is False
    assert cfg.track_1.min_vpin_when_ready == 0.50
    assert cfg.track_2.min_vpin_when_ready == 0.50
    assert cfg.track_1.min_streak_dominance_ratio == 1.0
    assert cfg.track_2.min_streak_dominance_ratio == 1.0
    assert cfg.track_1.chase_max_vwap_dist_pct is None
    assert cfg.track_2.chase_max_vwap_dist_pct is None
    assert cfg.track_1.allow_open_premarket_spread_scaling is False
    assert cfg.track_1.open_premarket_spread_mult == 1.0
    assert cfg.track_1.open_premarket_burst_min_dollar_vol_5s is None
    assert cfg.track_1.enable_ofi_quote_lag_override is False
    assert cfg.track_1.ofi_quote_lag_min_one_sided_ratio is None
    assert cfg.track_1.ofi_quote_lag_min_streak is None

    # Opt-in flags without explicit bounds MUST fail closed via Pydantic validator
    with pytest.raises(ValidationError):
        cfg.track_1.model_copy(update={"allow_open_premarket_spread_scaling": True})
        SubSecondIgnitionConfig(
            track_1=cfg.track_1.model_dump() | {"allow_open_premarket_spread_scaling": True}
        )
    with pytest.raises(ValidationError):
        SubSecondIgnitionConfig(
            track_1=cfg.track_1.model_dump() | {"enable_ofi_quote_lag_override": True}
        )

    # Symmetric ADR-0052 abs(daily_change_pct) >= 12% rejects BOTH directions (e.g. -14% on LONG)
    t_eval = T0_RTH + timedelta(seconds=65)
    t_long, q_long = _build_calm_plus_ignition_stream(
        symbol="NVDA",
        base_price=125.0,
        side="LONG",
        t_end=t_eval,
        burst_trades=10,
        burst_size=250.0,
    )
    st_long = compute_subsecond_microstructure_snapshot(
        t_long, q_long, as_of_utc=t_eval, default_vpin_bucket_volume=1_000_000.0
    )["NVDA"]
    assert st_long.vpin.vpin_ready is False
    sig_no_vpin = evaluate_subsecond_ignition(
        st_long,
        meta=SymbolMetadata(
            symbol="NVDA",
            sector_code="XLK",
            daily_dollar_vol=800_000_000.0,
            daily_change_pct=1.0,
        ),
    )
    # P2: VPIN not ready awards 0.0 VPIN points (only freshness <= 4.0)
    assert sig_no_vpin.pillar_scores["vpin_turning_freshness"] <= 4.0

    sig_sym_h128 = evaluate_subsecond_ignition(
        st_long,
        meta=SymbolMetadata(
            symbol="NVDA",
            sector_code="XLK",
            daily_dollar_vol=800_000_000.0,
            daily_change_pct=-14.5,
        ),
    )
    assert sig_sym_h128.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    assert "H128_DAILY_EXTENSION_CEILING" in sig_sym_h128.chase_reject_reasons


def test_p1_2_replay_point_in_time_metadata_and_baseline_causality(tmp_path: Path) -> None:
    """P1-2: Replay rejects unstamped/future metadata or baselines and is prefix-invariant."""
    t_start = T0_RTH + timedelta(seconds=55)
    t_end = T0_RTH + timedelta(seconds=65)
    trades, quotes = _build_calm_plus_ignition_stream(
        symbol="NVDA", base_price=125.0, side="LONG", t_end=t_end, burst_trades=10, burst_size=250.0
    )
    t_df = pl.DataFrame(trades)
    q_df = pl.DataFrame(quotes)

    # Static unstamped metadata fails closed
    with pytest.raises(MicrostructureCausalError):
        replay_sip_parquet_to_ignition(
            trades=t_df,
            quotes=q_df,
            start_utc=t_start,
            end_utc=t_end,
            metadata_by_symbol={"NVDA": SymbolMetadata(symbol="NVDA", daily_dollar_vol=8e8)},
        )

    # Metadata stamped AFTER grid_start in metadata_by_symbol fails closed
    with pytest.raises(MicrostructureCausalError):
        replay_sip_parquet_to_ignition(
            trades=t_df,
            quotes=q_df,
            start_utc=t_start,
            end_utc=t_end,
            metadata_by_symbol={
                "NVDA": SymbolMetadata(
                    symbol="NVDA",
                    as_of_utc=t_end,
                    daily_dollar_vol=8e8,
                )
            },
        )

    # Unstamped external volume baseline fails closed in replay
    with pytest.raises(MicrostructureCausalError):
        replay_sip_parquet_to_ignition(
            trades=t_df,
            quotes=q_df,
            start_utc=t_start,
            end_utc=t_end,
            expected_5s_volume_by_symbol={"NVDA": 50.0},
        )

    # Direct evaluate_subsecond_ignition rejects meta.as_of_utc > state.as_of_utc
    st = compute_subsecond_microstructure_snapshot(t_df, q_df, as_of_utc=t_end)["NVDA"]
    with pytest.raises(MicrostructureCausalError):
        evaluate_subsecond_ignition(
            st,
            meta=SymbolMetadata(
                symbol="NVDA",
                as_of_utc=t_end + timedelta(microseconds=1),
                daily_dollar_vol=8e8,
            ),
        )

    # Point-in-time metadata_history_by_symbol is strictly causal: mutating future meta at t_end+1s
    # leaves the replay up to t_end bit-for-bit identical!
    early_meta = SymbolMetadata(
        symbol="NVDA",
        as_of_utc=T0_RTH,
        sector_code="XLK",
        daily_dollar_vol=800_000_000.0,
        daily_change_pct=1.0,
    )
    future_meta = SymbolMetadata(
        symbol="NVDA",
        as_of_utc=t_end + timedelta(seconds=1),
        sector_code="XLK",
        daily_dollar_vol=800_000_000.0,
        daily_change_pct=25.0,
    )
    rep_base = replay_sip_parquet_to_ignition(
        trades=t_df,
        quotes=q_df,
        start_utc=t_start,
        end_utc=t_end,
        metadata_history_by_symbol={"NVDA": [early_meta]},
        expected_5s_volume_by_symbol={"NVDA": 100.0},
        baseline_as_of_utc=T0_RTH,
    )
    rep_with_future = replay_sip_parquet_to_ignition(
        trades=t_df,
        quotes=q_df,
        start_utc=t_start,
        end_utc=t_end,
        metadata_history_by_symbol={"NVDA": [early_meta, future_meta]},
        expected_5s_volume_by_symbol={"NVDA": 100.0},
        baseline_as_of_utc=T0_RTH,
    )
    assert rep_base.manifest_sha256 == rep_with_future.manifest_sha256
    assert len(rep_base.fired_early_ignitions) >= 1


def test_p1_3_compounding_mature_n_maturity_dedup_and_origin_isolation() -> None:
    """P1-3: mature_n >= 30 enforces event_id dedup, causal maturity & origin isolation."""
    decision_ts = T0_RTH + timedelta(minutes=20)
    fired_ts = T0_RTH + timedelta(minutes=5)
    matured_past = decision_ts - timedelta(seconds=1)
    matured_future = decision_ts + timedelta(seconds=1)

    # (A) 30 identical copies of ONE event_id MUST deduplicate to mature_n == 1
    dup_30 = [
        GradedPostAlertOutcome(
            event_id="same_event_id_001",
            symbol="NVDA",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            fired_at_utc=fired_ts,
            matured_at_utc=matured_past,
            classification="FALSE_ALARM_NOISE",
            net_return_bps=-40.0,
        )
        for _ in range(30)
    ]
    fb_dup = build_compounding_tuning_feedback(dup_30, generated_at_utc=decision_ts)
    t1_dup = fb_dup.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_dup.mature_n == 1
    assert t1_dup.duplicate_events_excluded_n == 29
    assert t1_dup.statistically_ready is False
    assert t1_dup.recommended_action == "HOLD_INSUFFICIENT_SAMPLE"

    # (B) Conflicting duplicate event_id fails closed
    with pytest.raises(IgnitionSafetyError):
        build_compounding_tuning_feedback(
            [
                dup_30[0],
                dup_30[0].model_copy(update={"classification": "TRUE_EARLY_META_TREND"}),
            ],
            generated_at_utc=decision_ts,
        )

    # (C) 35 outcomes that mature +1s AFTER generated_at_utc are immature at decision time!
    future_maturing = [
        GradedPostAlertOutcome(
            event_id=f"fut_{i}",
            symbol="NVDA",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            fired_at_utc=fired_ts,
            matured_at_utc=matured_future,
            classification="TRUE_EARLY_META_TREND",
            net_return_bps=120.0,
        )
        for i in range(35)
    ]
    fb_fut = build_compounding_tuning_feedback(future_maturing, generated_at_utc=decision_ts)
    t1_fut = fb_fut.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_fut.mature_n == 0
    assert t1_fut.immature_at_decision_n == 35
    assert t1_fut.pending_n == 35
    assert t1_fut.statistically_ready is False
    assert t1_fut.recommended_action == "HOLD_INSUFFICIENT_SAMPLE"

    # (D) Replay-origin outcomes are excluded from live tuning feedback by default
    replay_only = [
        GradedPostAlertOutcome(
            event_id=f"rep_{i}",
            symbol="NVDA",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            fired_at_utc=fired_ts,
            matured_at_utc=matured_past,
            data_origin="PREWALL_SIP_PIT",
            classification="TRUE_EARLY_META_TREND",
            net_return_bps=100.0,
        )
        for i in range(35)
    ]
    fb_rep_default = build_compounding_tuning_feedback(replay_only, generated_at_utc=decision_ts)
    assert fb_rep_default.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].mature_n == 0
    assert fb_rep_default.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].excluded_origin_n == 35
    assert fb_rep_default.by_track[TRACK_1_TECHNICAL_SECTOR_MID_LARGE].recommended_action == (
        "HOLD_INSUFFICIENT_SAMPLE"
    )


def test_p1_4_and_p1_5_short_fail_closed_and_explicit_track_floor_enforcement() -> None:
    """P1-4: SHORT fails closed on missing/unconfirmed locate; P1-5: explicit_track obeys floors."""
    t_eval = T0_RTH + timedelta(seconds=65)
    sh_t, sh_q = _build_calm_plus_ignition_stream(
        symbol="AMD",
        base_price=150.0,
        side="SHORT",
        t_end=t_eval,
        burst_trades=10,
        burst_size=250.0,
    )
    st_sh = compute_subsecond_microstructure_snapshot(
        sh_t, sh_q, as_of_utc=t_eval, default_vpin_bucket_volume=200.0
    )["AMD"]

    # P1-4: meta=None MUST fail closed to SHORT_ELIGIBILITY_REJECT
    sig_no_meta = evaluate_subsecond_ignition(st_sh, meta=None)
    assert sig_no_meta.side == "SHORT"
    assert sig_no_meta.ignition_state == "SHORT_ELIGIBILITY_REJECT"
    assert "SHORT_LOCATE_METADATA_MISSING" in sig_no_meta.gate_reject_reasons

    # P1-4: unconfirmed shortable/ETB/SSR (None) MUST fail closed
    sig_unconfirmed = evaluate_subsecond_ignition(
        st_sh,
        meta=SymbolMetadata(
            symbol="AMD",
            sector_code="XLK",
            daily_dollar_vol=500_000_000.0,
        ),
    )
    assert sig_unconfirmed.ignition_state == "SHORT_ELIGIBILITY_REJECT"
    assert "SHORT_SHORTABLE_UNCONFIRMED" in sig_unconfirmed.gate_reject_reasons
    assert "SHORT_ETB_UNCONFIRMED" in sig_unconfirmed.gate_reject_reasons
    assert "SHORT_SSR_STATUS_UNCONFIRMED" in sig_unconfirmed.gate_reject_reasons

    # P1-5: explicit_track=TRACK_1 cannot bypass adverse watch, px < 10, dvol < 15M, or >18bp
    st_low = st_sh.model_copy(update={"last_price": 3.0, "spread_bps": 4.0})
    trk, tid, tier, _ = classify_symbol_track_and_tier(
        st_low,
        SymbolMetadata(
            symbol="AMD",
            explicit_track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            adverse_selection_watch=True,
            daily_dollar_vol=1_000_000.0,
        ),
    )
    assert trk == TRACK_2_SMALL_CAP_EARLY_EXTREME and tid == 2
    assert tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    st_wide = st_sh.model_copy(update={"spread_bps": 22.0})
    trk_w, tid_w, tier_w, _ = classify_symbol_track_and_tier(
        st_wide,
        SymbolMetadata(
            symbol="AMD",
            explicit_track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            daily_dollar_vol=500_000_000.0,
        ),
    )
    assert trk_w == TRACK_2_SMALL_CAP_EARLY_EXTREME and tid_w == 2
    assert tier_w == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"


def test_p1_6_p1_7_p1_8_and_microstructure_p2_hardening(tmp_path: Path) -> None:
    """P1-6 strict prior quote default, P1-7 ns plausibility, P1-8 uniform quote_delay_ns & P2s."""
    # P1-6: Default strict_preceding_quote=True excludes same-ns trade-induced quote update
    t0 = T0_RTH
    quotes_p16 = [
        {
            "symbol": "TEST",
            "timestamp": t0 - timedelta(milliseconds=1),
            "bid_price": 10.00,
            "bid_size": 200.0,
            "ask_price": 10.01,
            "ask_size": 200.0,
        },
        # Trade-induced same-ns quote jumping higher (10.01 x 10.03, mid 10.02) would flip buy->sell
        {
            "symbol": "TEST",
            "timestamp": t0,
            "bid_price": 10.01,
            "bid_size": 200.0,
            "ask_price": 10.03,
            "ask_size": 200.0,
        },
    ]
    trades_p16 = [{"symbol": "TEST", "timestamp": t0, "price": 10.01, "size": 100.0}]
    lr_default = classify_lee_ready_polars(trades_p16, quotes_p16)
    assert lr_default.get_column("aggressor_side")[0] == 1
    assert lr_default.get_column("bid_price")[0] == pytest.approx(10.00)
    assert lr_default.get_column("ask_price")[0] == pytest.approx(10.01)

    # P1-7: Seconds/ms/us integers in ts_ns or timestamp Int64 fail closed (never silently 1970)
    for bad_epoch in (1_773_154_800, 1_773_154_800_000, 1_773_154_800_000_000):
        with pytest.raises(MicrostructureCausalError):
            ns_to_utc_datetime(bad_epoch)
        with pytest.raises(MicrostructureCausalError):
            normalize_trades_frame(
                pl.DataFrame(
                    {"symbol": ["NVDA"], "ts_ns": [bad_epoch], "price": [100.0], "size": [10.0]}
                )
            )
        with pytest.raises(MicrostructureCausalError):
            normalize_quotes_frame(
                pl.DataFrame(
                    {
                        "symbol": ["NVDA"],
                        "ts_ns": [bad_epoch],
                        "bid_price": [99.9],
                        "bid_size": [100.0],
                        "ask_price": [100.1],
                        "ask_size": [100.0],
                    }
                )
            )

    # P1-8: quote_delay_ns=2s hides quotes inside (as_of - 2s, as_of] from ALL quote features
    t_as_of = T0_RTH + timedelta(seconds=10)
    q_visible_ts = t_as_of - timedelta(seconds=3)
    q_delayed_ts = t_as_of - timedelta(milliseconds=500)
    quotes_p18 = [
        {
            "symbol": "NVDA",
            "timestamp": q_visible_ts,
            "bid_price": 100.00,
            "bid_size": 400.0,
            "ask_price": 100.02,
            "ask_size": 400.0,
        },
        # Quote inside (as_of - 2s, as_of] MUST NOT leak into NBBO, spread, or horizon OFI!
        {
            "symbol": "NVDA",
            "timestamp": q_delayed_ts,
            "bid_price": 101.00,
            "bid_size": 900.0,
            "ask_price": 101.10,
            "ask_size": 100.0,
        },
    ]
    trades_p18 = [{"symbol": "NVDA", "timestamp": t_as_of, "price": 100.02, "size": 50.0}]
    st_p18 = compute_subsecond_microstructure_snapshot(
        trades_p18,
        quotes_p18,
        as_of_utc=t_as_of,
        quote_delay_ns=2_000_000_000,
    )["NVDA"]
    assert st_p18.bid_price == pytest.approx(100.00)
    assert st_p18.ask_price == pytest.approx(100.02)
    assert st_p18.quote_age_sec == pytest.approx(3.0)
    assert st_p18.horizons[1].quote_updates == 0
    assert st_p18.horizons[1].ofi_raw == pytest.approx(0.0)

    # P2-4: CKS OFI resets across 24h day gap
    ofi_gap = compute_cks_ofi_polars(
        [
            {
                "symbol": "GAP",
                "timestamp": T0_RTH,
                "bid_price": 100.00,
                "bid_size": 100.0,
                "ask_price": 100.02,
                "ask_size": 100.0,
            },
            {
                "symbol": "GAP",
                "timestamp": T0_RTH + timedelta(hours=24),
                "bid_price": 105.00,
                "bid_size": 5000.0,
                "ask_price": 105.05,
                "ask_size": 100.0,
            },
        ]
    )
    assert ofi_gap.get_column("ofi_event").to_list() == [0.0, 0.0]

    # P2-5: VPIN 10 * 0.1 shares with bucket=1.0 completes 1 exact bucket (float tolerance)
    tr_dec = pl.DataFrame(
        {
            "symbol": ["DEC"] * 10,
            "ts_ns": [1_757_944_800_000_000_000 + i * 1_000_000 for i in range(10)],
            "size": [0.1] * 10,
            "buy_volume": [0.1] * 10,
        }
    )
    vpin_dec = compute_vpin_from_classified_trades(
        tr_dec, symbol="DEC", bucket_volume=1.0, window_buckets=5, min_buckets=1
    )
    assert vpin_dec.completed_buckets == 1
    assert vpin_dec.open_bucket_fill_ratio == pytest.approx(0.0)
    assert vpin_dec.vpin == pytest.approx(1.0)

    # P2-6: BVC rejects bool, 0, and negative parameters fail-closed
    for bad_kw in (
        {"min_buckets": 0},
        {"min_buckets": True},
        {"sigma_lookback": -5},
        {"window_buckets": True},
    ):
        with pytest.raises(MicrostructureCausalError):
            compute_bvc_vpin_from_bars(
                [100.0, 101.0], [10.0, 10.0], symbol="B", bucket_volume=5.0, **bad_kw
            )

    # P2-9: Non-last-sale SIP trade conditions (Z/U/W/4) are excluded from Lee-Ready / VWAP
    mixed_t = [
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=1),
            "price": 100.02,
            "size": 50.0,
            "conditions": "F",
        },
        {
            "symbol": "NVDA",
            "timestamp": t0 + timedelta(seconds=2),
            "price": 80.00,
            "size": 5000.0,
            "conditions": "Z",
        },
    ]
    mixed_q = [
        {
            "symbol": "NVDA",
            "timestamp": t0,
            "bid_price": 100.00,
            "bid_size": 200.0,
            "ask_price": 100.02,
            "ask_size": 200.0,
        }
    ]
    st_clean = compute_subsecond_microstructure_snapshot(
        mixed_t, mixed_q, as_of_utc=t0 + timedelta(seconds=3)
    )["NVDA"]
    assert st_clean.last_price == pytest.approx(100.02)
    assert st_clean.causal_vwap == pytest.approx(100.02)

    # P2-10: Alpaca client silent limit truncation fails closed
    class _TruncatedClient:
        def get_stock_trades(self, req: Any) -> dict[str, list[Trade]]:
            return {
                "NVDA": [
                    Trade(
                        "NVDA",
                        {
                            "t": (t0 + timedelta(seconds=1)).isoformat(),
                            "x": "Q",
                            "p": 120.02,
                            "s": 100,
                            "i": 1,
                            "c": ["F"],
                            "z": "C",
                        },
                    )
                ]
            }

        def get_stock_quotes(self, req: Any) -> dict[str, list[Quote]]:
            return {}

    with pytest.raises(MicrostructureCausalError):
        fetch_alpaca_sip_trades_and_quotes(
            _TruncatedClient(),
            ["NVDA"],
            start_utc=t0,
            end_utc=t0 + timedelta(seconds=5),
            limit=1,
        )

    # P2: Persistent DuckDB compounding hook enforces session lockdown + symbol/list-cond hygiene
    norm_df = normalize_trades_frame(
        pl.DataFrame(
            {
                "symbol": ["NASDAQ: NVDA"],
                "ts_ns": [1_757_944_800_000_000_000],
                "price": [100.0],
                "size": [10.0],
                "conditions": [["F", " ", ""]],
            }
        )
    )
    assert norm_df.get_column("symbol")[0] == "NVDA"
    assert norm_df.get_column("conditions")[0] == "F"

    with SubSecondCompoundingHook(tmp_path / "locked.duckdb") as hook:
        ext_access = hook._con.execute(
            "SELECT current_setting('enable_external_access')"
        ).fetchone()
        assert ext_access is not None and str(ext_access[0]).lower() == "false"
