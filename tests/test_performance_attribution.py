"""Deterministic unit tests for FIFO round-trip attribution, LIVE1 stats, RPM & MTF summaries."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from tier0_sota.live.performance import (
    PaperPerformanceAggregator,
    compute_fifo_roundtrip_attribution,
)


def _create_tca_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE paper_tca_fills ("
        "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
        "symbol VARCHAR, side VARCHAR, filled_qty DOUBLE, fill_price DOUBLE, "
        "execution_bps DOUBLE, delay_bps DOUBLE, implementation_shortfall_bps DOUBLE, "
        "total_net_cost_bps DOUBLE, commission_usd DOUBLE, borrow_fee_usd DOUBLE, "
        "borrow_bps DOUBLE, markout_60s_bps DOUBLE, execution_id VARCHAR)"
    )


def test_compute_fifo_roundtrip_attribution_scale_short_flip_and_open_inventory() -> None:
    """Exact Decimal FIFO handles scale-ins, commissions, shorts, flips & ignores open inventory."""
    fills = [
        # Long scale-in + exit -> net +150 - 3 = +147
        {
            "ts_utc": "2026-11-30T10:00:00Z",
            "account": "ALPACA_PA1",
            "symbol": "NVDA",
            "side": "BUY",
            "filled_qty": Decimal("50"),
            "fill_price": Decimal("10.00"),
            "commission_usd": Decimal("1.00"),
            "borrow_fee_usd": Decimal("0"),
        },
        {
            "ts_utc": "2026-11-30T10:01:00Z",
            "account": "ALPACA_PA1",
            "symbol": "NVDA",
            "side": "BUY",
            "filled_qty": Decimal("50"),
            "fill_price": Decimal("11.00"),
            "commission_usd": Decimal("1.00"),
            "borrow_fee_usd": Decimal("0"),
        },
        {
            "ts_utc": "2026-11-30T10:02:00Z",
            "account": "ALPACA_PA1",
            "symbol": "NVDA",
            "side": "SELL",
            "filled_qty": Decimal("100"),
            "fill_price": Decimal("12.00"),
            "commission_usd": Decimal("1.00"),
            "borrow_fee_usd": Decimal("0"),
        },
        # Short entry + losing cover + flip to 10-sh open long (open lot must NOT invent PnL)
        {
            "ts_utc": "2026-11-30T10:03:00Z",
            "account": "ALPACA_PA1",
            "symbol": "SOXL",
            "side": "SELL_SHORT",
            "filled_qty": Decimal("20"),
            "fill_price": Decimal("30.00"),
            "commission_usd": Decimal("0"),
            "borrow_fee_usd": Decimal("1.50"),
        },
        {
            "ts_utc": "2026-11-30T10:04:00Z",
            "account": "ALPACA_PA1",
            "symbol": "SOXL",
            "side": "BUY",
            "filled_qty": Decimal("30"),
            "fill_price": Decimal("32.50"),
            "commission_usd": Decimal("0"),
            "borrow_fee_usd": Decimal("0"),
        },
        # Pure open position on AAPL -> zero realized PnL
        {
            "ts_utc": "2026-11-30T10:05:00Z",
            "account": "ALPACA_PA1",
            "symbol": "AAPL",
            "side": "BUY",
            "filled_qty": Decimal("10"),
            "fill_price": Decimal("200.00"),
            "commission_usd": Decimal("0"),
            "borrow_fee_usd": Decimal("0"),
        },
    ]

    rep = compute_fifo_roundtrip_attribution(fills)
    assert rep["roundtrips"] == 2
    assert rep["win_count"] == 1
    assert rep["loss_count"] == 1
    assert rep["win_rate"] == 0.5
    # NVDA: +147.00; SOXL: (30 - 32.5)*20 - 1.50 = -51.50; net = +95.50
    assert rep["realized_pnl_usd"] == pytest.approx(95.50)
    assert rep["avg_win_usd"] == pytest.approx(147.0)
    assert rep["avg_loss_usd"] == pytest.approx(-51.5)
    assert rep["profit_factor"] == pytest.approx(round(147.0 / 51.5, 4))
    assert rep["expectancy_usd"] == pytest.approx(47.75)
    assert rep["open_inventory_lots"] == 2  # 10 SOXL + 10 AAPL open
    assert rep["per_symbol_roundtrip_pnl"]["NVDA"]["realized_pnl_usd"] == 147.0
    assert rep["per_symbol_roundtrip_pnl"]["SOXL"]["realized_pnl_usd"] == -51.5
    assert "AAPL" not in rep["per_symbol_roundtrip_pnl"]


def test_aggregator_computes_fifo_live1_rpm_breakdown_and_mtf_summary(tmp_path: Path) -> None:
    """PaperPerformanceAggregator populates FIFO PnL, LIVE1 DuckDB, RPM 60s & MTF summary."""
    manifests = tmp_path / "manifests"
    live_manifests = tmp_path / "live" / "manifests"
    manifests.mkdir(parents=True)
    live_manifests.mkdir(parents=True)
    now_iso = datetime.now(UTC).isoformat()

    insert_sql = (
        "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    with duckdb.connect(str(manifests / "paper_lane_pa1.duckdb")) as conn:
        _create_tca_table(conn)
        conn.executemany(
            insert_sql,
            [
                (
                    "2026-11-30T10:00:00Z",
                    "ALPACA_PA1",
                    "L1_ORB_BURST",
                    "ord-1",
                    "NVDA",
                    "BUY",
                    10.0,
                    100.0,
                    1.0,
                    0.5,
                    1.5,
                    1.5,
                    0.0,
                    0.0,
                    0.0,
                    2.0,
                    "exec-1",
                ),
                (
                    "2026-11-30T10:05:00Z",
                    "ALPACA_PA1",
                    "L1_ORB_BURST",
                    "ord-2",
                    "NVDA",
                    "SELL",
                    10.0,
                    105.0,
                    1.0,
                    0.5,
                    1.5,
                    1.5,
                    0.0,
                    0.0,
                    0.0,
                    -1.0,
                    "exec-2",
                ),
                # Open inventory only -> must not affect realized_pnl_usd
                (
                    "2026-11-30T10:06:00Z",
                    "ALPACA_PA1",
                    "L1_ORB_BURST",
                    "ord-3",
                    "AMD",
                    "BUY",
                    5.0,
                    150.0,
                    0.5,
                    0.0,
                    0.5,
                    0.5,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "exec-3",
                ),
            ],
        )

    with duckdb.connect(str(live_manifests / "paper_lane_live1.duckdb")) as conn:
        _create_tca_table(conn)
        conn.executemany(
            insert_sql,
            [
                (
                    "2026-11-30T10:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1_LOSSLESS_TRAIL",
                    "live-1",
                    "SOXL",
                    "BUY",
                    1.0,
                    40.0,
                    1.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    "exec-l1",
                ),
                (
                    "2026-11-30T10:04:00Z",
                    "ALPACA_LIVE1",
                    "LV1_LOSSLESS_TRAIL",
                    "live-2",
                    "SOXL",
                    "SELL",
                    1.0,
                    41.25,
                    1.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.5,
                    "exec-l2",
                ),
            ],
        )

    (manifests / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "status": "SUPERVISING",
                "entry_fault": False,
                "entry_repegs_total": 14,
                "passive_entry_fills_total": 9,
                "rpm_activity_breakdown_60s": {
                    "entries_60s": 4,
                    "exits_60s": 2,
                    "stop_ratchets_60s": 18,
                    "entry_repegs_60s": 3,
                    "nbbo_keepalive_polls_60s": 12,
                },
                "rate_budget_live_rpm": {
                    "per_account": {
                        "ALPACA_PA1": {
                            "max_rpm": 1000,
                            "exit_reserve_rpm": 100,
                            "used_rpm_60s": 40,
                        },
                        "ALPACA_PA2": {
                            "max_rpm": 1000,
                            "exit_reserve_rpm": 100,
                            "used_rpm_60s": 20,
                        },
                        "ALPACA_PA3": {
                            "max_rpm": 1000,
                            "exit_reserve_rpm": 100,
                            "used_rpm_60s": 15,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "multi_interval_sota_decision_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.multi-interval-sota-decision.v1",
                "generated_at_utc": now_iso,
                "market_indicator_mtf_sync": {
                    "mtf_sync_state": "PULLBACK_LONG_DIP",
                    "long_bias_score": 0.72,
                    "short_bias_score": 0.18,
                },
                "symbol_mtf_decisions": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "mtf_alignment_score": 0.85,
                        "recommended_side": "LONG",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    doc = PaperPerformanceAggregator(manifests).aggregate()
    assert doc["summary"]["roundtrips"] == 1
    assert doc["summary"]["realized_pnl_usd"] == 50.0
    assert doc["summary"]["win_count"] == 1
    assert doc["summary"]["loss_count"] == 0
    assert doc["summary"]["win_rate"] == 1.0
    assert doc["summary"]["avg_win_usd"] == 50.0
    assert doc["summary"]["expectancy_usd"] == 50.0
    assert doc["per_lane"]["ALPACA_PA1"]["realized_pnl_usd"] == 50.0
    assert doc["per_symbol_roundtrip_pnl"]["NVDA"]["realized_pnl_usd"] == 50.0
    assert "AMD" not in doc["per_symbol_roundtrip_pnl"]

    live1 = doc["live_1share_performance"]
    assert live1["present"] is True
    assert live1["account"] == "ALPACA_LIVE1"
    assert live1["roundtrips"] == 1
    assert live1["realized_pnl_usd"] == 1.25
    assert live1["win_rate"] == 1.0

    rpm_b = doc["rpm_activity_breakdown_60s"]
    assert rpm_b["entries_60s"] == 4
    assert rpm_b["exits_60s"] == 2
    assert rpm_b["stop_ratchets_60s"] == 18
    assert rpm_b["entry_repegs_60s"] == 3
    assert rpm_b["nbbo_keepalive_polls_60s"] == 12
    assert rpm_b["exit_reserve_rpm_remaining"] == 300

    mtf = doc["multi_interval_sota_decisions"]
    assert mtf["present"] is True
    assert mtf["mtf_sync_state"] == "PULLBACK_LONG_DIP"
    assert mtf["symbols_count"] == 1
    assert mtf["top_decisions"][0]["symbol"] == "NVDA"
