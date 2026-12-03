"""Deterministic unit tests for FIFO round-trip attribution, LIVE1 stats, RPM & MTF summaries."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest

from tier0_sota.live.performance import (
    PaperPerformanceAggregator,
    _collect_live_entry_decision_stats,
    build_live_lane_performance_manifest,
    build_unified_performance_scoreboard,
    compute_fifo_roundtrip_attribution,
    normalize_entry_origin,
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


def _create_entry_decisions_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE paper_entry_decisions ("
        "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
        "origin VARCHAR, entry_authority VARCHAR, adopted_external BOOLEAN, "
        "decided_at TIMESTAMPTZ, closed_at TIMESTAMPTZ, close_cause VARCHAR)"
    )


def test_normalize_entry_origin_buckets_and_fail_closed_unknown() -> None:
    """Canonical origin normalization separates scanner, operator, adopted, custom, and UNKNOWN."""
    assert normalize_entry_origin("SCANNER_AUTO") == "SCANNER_AUTO"
    assert normalize_entry_origin("OWNER_1SHARE_MICRO_LIVE_FIRST_HINT") == "SCANNER_AUTO"
    assert normalize_entry_origin("OWNER_CONFIDENCE_SCALED_LIVE_FIRST_HINT") == "SCANNER_AUTO"
    assert normalize_entry_origin("first_hint") == "SCANNER_AUTO"
    assert normalize_entry_origin("OPERATOR_CONFIRMED") == "OPERATOR_CONFIRMED"
    assert normalize_entry_origin("tv_half_auto_long") == "OPERATOR_CONFIRMED"
    assert normalize_entry_origin("OWNER_ADOPTED") == "OWNER_ADOPTED"
    assert normalize_entry_origin("ADOPTED_EXTERNAL_POSITION") == "OWNER_ADOPTED"
    assert normalize_entry_origin(None, adopted_external=True) == "OWNER_ADOPTED"
    assert normalize_entry_origin(None) == "UNKNOWN"
    assert normalize_entry_origin("") == "UNKNOWN"
    assert normalize_entry_origin("   ") == "UNKNOWN"
    assert normalize_entry_origin("K4_EMERGENCY_FLATTEN") == "K4_EMERGENCY_FLATTEN"


def test_results_by_origin_multi_origin_pnl_pf_is_bps_and_edge_cases(tmp_path: Path) -> None:
    """_collect_live_entry_decision_stats & scoreboard separate origins with exact Decimal stats."""
    manifests = tmp_path / "manifests"
    live_manifests = tmp_path / "live" / "manifests"
    manifests.mkdir(parents=True)
    live_manifests.mkdir(parents=True)
    live_duck = live_manifests / "paper_lane_live1.duckdb"

    with duckdb.connect(str(live_duck)) as conn:
        _create_entry_decisions_table(conn)
        _create_tca_table(conn)
        conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN entry_client_order_id VARCHAR")
        conn.executemany(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                # SCANNER_AUTO: 1 win (+10.00) + 1 loss (-4.00) -> PnL +6.00, WR 0.5, PF 2.5
                (
                    "cid-scan-1",
                    "NVDA",
                    "LONG",
                    "OWNER_1SHARE_MICRO_LIVE_FIRST_HINT",
                    "OPERATOR_CONFIRMED",
                    False,
                    "2026-11-30T14:00:00Z",
                    "2026-11-30T14:05:00Z",
                    "PROTECTIVE_STOP",
                ),
                (
                    "cid-scan-2",
                    "AMD",
                    "LONG",
                    "SCANNER_AUTO",
                    "AUTONOMOUS",
                    False,
                    "2026-11-30T14:10:00Z",
                    "2026-11-30T14:15:00Z",
                    "PROTECTIVE_STOP",
                ),
                # OPERATOR_CONFIRMED: 1 win (+25.00), 0 losses -> WR 1.0, PF None (zero-loss edge)
                (
                    "cid-op-1",
                    "AAPL",
                    "LONG",
                    "OPERATOR_CONFIRMED",
                    "OPERATOR_CONFIRMED",
                    False,
                    "2026-11-30T14:20:00Z",
                    "2026-11-30T14:25:00Z",
                    "MANUAL_EXIT",
                ),
                # OWNER_ADOPTED: 1 loss (-5.50), 0 wins -> WR 0.0, PF 0.0 (zero-win edge)
                (
                    "cid-own-1",
                    "MSFT",
                    "LONG",
                    "ADOPTED_EXTERNAL_POSITION",
                    "OWNER_ADOPTED",
                    True,
                    "2026-11-30T14:30:00Z",
                    "2026-11-30T14:35:00Z",
                    "PROTECTIVE_STOP",
                ),
                # Custom explicit origin with open decision & zero fills -> fail-closed nulls
                (
                    "cid-custom-1",
                    "META",
                    "LONG",
                    "CUSTOM_PLAYBOOK",
                    "OPERATOR_CONFIRMED",
                    False,
                    "2026-11-30T14:40:00Z",
                    None,
                    None,
                ),
                # Missing/NULL origin -> UNKNOWN bucket, fail-closed
                (
                    "cid-null-1",
                    "TSLA",
                    "LONG",
                    None,
                    None,
                    False,
                    "2026-11-30T14:45:00Z",
                    "2026-11-30T14:50:00Z",
                    "MANUAL_EXIT",
                ),
            ],
        )
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                # SCANNER_AUTO trade 1 (NVDA): buy 2 @ 100, sell 2 @ 105 -> +10.00, IS bps: 2.0, 4.0
                (
                    "2026-11-30T14:00:05Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-s1-in",
                    "NVDA",
                    "BUY",
                    2.0,
                    100.0,
                    1.0,
                    1.0,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-s1-in",
                    "cid-scan-1",
                ),
                (
                    "2026-11-30T14:04:55Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-s1-out",
                    "NVDA",
                    "SELL",
                    2.0,
                    105.0,
                    2.0,
                    2.0,
                    4.0,
                    4.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-s1-out",
                    "cid-scan-1",
                ),
                # SCANNER_AUTO trade 2 (AMD): buy 2 @ 50, sell 2 @ 48 -> -4.00, IS bps: 6.0, 8.0
                (
                    "2026-11-30T14:10:05Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-s2-in",
                    "AMD",
                    "BUY",
                    2.0,
                    50.0,
                    3.0,
                    3.0,
                    6.0,
                    6.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-s2-in",
                    "cid-scan-2",
                ),
                (
                    "2026-11-30T14:14:55Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-s2-out",
                    "AMD",
                    "SELL",
                    2.0,
                    48.0,
                    4.0,
                    4.0,
                    8.0,
                    8.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-s2-out",
                    "cid-scan-2",
                ),
                # OPERATOR_CONFIRMED (AAPL): buy 5 @ 200, sell 5 @ 205 -> +25.00, IS bps: 1.5, 2.5
                (
                    "2026-11-30T14:20:05Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-o1-in",
                    "AAPL",
                    "BUY",
                    5.0,
                    200.0,
                    1.0,
                    0.5,
                    1.5,
                    1.5,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-o1-in",
                    "cid-op-1",
                ),
                (
                    "2026-11-30T14:24:55Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-o1-out",
                    "AAPL",
                    "SELL",
                    5.0,
                    205.0,
                    2.0,
                    0.5,
                    2.5,
                    2.5,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-o1-out",
                    "cid-op-1",
                ),
                # OWNER_ADOPTED (MSFT): buy 1 @ 400 (comm 0.50), sell 1 @ 395 -> -5.50, IS: 3.0, 5.0
                (
                    "2026-11-30T14:30:05Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-a1-in",
                    "MSFT",
                    "BUY",
                    1.0,
                    400.0,
                    1.5,
                    1.5,
                    3.0,
                    3.0,
                    0.5,
                    0.0,
                    0.0,
                    0.0,
                    "ex-a1-in",
                    "cid-own-1",
                ),
                (
                    "2026-11-30T14:34:55Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-a1-out",
                    "MSFT",
                    "SELL",
                    1.0,
                    395.0,
                    2.5,
                    2.5,
                    5.0,
                    5.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-a1-out",
                    "cid-own-1",
                ),
                # UNKNOWN (TSLA): buy 1 @ 300, sell 1 @ 303 -> +3.00, IS bps: 10.0, 12.0
                (
                    "2026-11-30T14:45:05Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-u1-in",
                    "TSLA",
                    "BUY",
                    1.0,
                    300.0,
                    5.0,
                    5.0,
                    10.0,
                    10.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-u1-in",
                    "cid-null-1",
                ),
                (
                    "2026-11-30T14:49:55Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-u1-out",
                    "TSLA",
                    "SELL",
                    1.0,
                    303.0,
                    6.0,
                    6.0,
                    12.0,
                    12.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-u1-out",
                    "cid-null-1",
                ),
            ],
        )

    stats = _collect_live_entry_decision_stats(live_duck)
    assert stats["present"] is True
    assert stats["total_decisions"] == 6
    assert stats["open_decisions"] == 1
    assert stats["closed_decisions"] == 5
    by_origin = stats["results_by_origin"]
    assert list(by_origin.keys()) == [
        "SCANNER_AUTO",
        "OPERATOR_CONFIRMED",
        "OWNER_ADOPTED",
        "CUSTOM_PLAYBOOK",
        "UNKNOWN",
    ]

    scan = by_origin["SCANNER_AUTO"]
    assert scan["decisions_count"] == 2
    assert scan["trade_count"] == 2
    assert scan["roundtrips"] == 2
    assert scan["win_count"] == 1
    assert scan["loss_count"] == 1
    assert scan["realized_pnl_usd"] == pytest.approx(6.0)
    assert scan["win_rate"] == pytest.approx(0.5)
    assert scan["profit_factor"] == pytest.approx(2.5)
    assert scan["tca_fills_count"] == 4
    assert scan["mean_is_bps"] == pytest.approx(5.0)
    assert scan["raw_origins"] == ["OWNER_1SHARE_MICRO_LIVE_FIRST_HINT", "SCANNER_AUTO"]

    op = by_origin["OPERATOR_CONFIRMED"]
    assert op["decisions_count"] == 1
    assert op["trade_count"] == 1
    assert op["realized_pnl_usd"] == pytest.approx(25.0)
    assert op["win_rate"] == pytest.approx(1.0)
    assert op["profit_factor"] is None  # zero-loss edge case: never inf / ZeroDivisionError
    assert op["mean_is_bps"] == pytest.approx(2.0)

    own = by_origin["OWNER_ADOPTED"]
    assert own["decisions_count"] == 1
    assert own["trade_count"] == 1
    assert own["realized_pnl_usd"] == pytest.approx(-5.5)
    assert own["win_rate"] == pytest.approx(0.0)
    assert own["profit_factor"] == pytest.approx(0.0)
    assert own["mean_is_bps"] == pytest.approx(4.0)

    custom = by_origin["CUSTOM_PLAYBOOK"]
    assert custom["decisions_count"] == 1
    assert custom["open_decisions"] == 1
    assert custom["trade_count"] == 0
    assert custom["realized_pnl_usd"] == pytest.approx(0.0)
    assert custom["win_rate"] is None
    assert custom["profit_factor"] is None
    assert custom["mean_is_bps"] is None

    unk = by_origin["UNKNOWN"]
    assert unk["decisions_count"] == 1
    assert unk["raw_origins"] == ["NULL"]
    assert unk["realized_pnl_usd"] == pytest.approx(3.0)
    assert unk["profit_factor"] is None
    assert unk["mean_is_bps"] == pytest.approx(11.0)

    # Verify live lane performance manifest & scoreboard propagate results_by_origin.
    live_manifest = build_live_lane_performance_manifest(
        manifests, live_manifest_dir=live_manifests
    )
    assert live_manifest["live_summary"]["results_by_origin"] == by_origin
    assert live_manifest["entry_decision_lifecycle"]["results_by_origin"] == by_origin
    assert live_manifest["unified_performance_scoreboard"]["live"]["results_by_origin"] == by_origin

    # Direct scoreboard call without live_perf also resolves from sibling live DuckDB.
    direct_sb = build_unified_performance_scoreboard(manifests)
    assert direct_sb["live"]["results_by_origin"] == by_origin


def test_results_by_origin_empty_and_missing_duckdb_fail_closed(tmp_path: Path) -> None:
    """Missing DuckDB or empty tables produce empty results_by_origin without errors."""
    missing = tmp_path / "live" / "manifests" / "paper_lane_live1.duckdb"
    stats_missing = _collect_live_entry_decision_stats(missing)
    assert stats_missing["present"] is False
    assert stats_missing["results_by_origin"] == {}

    missing.parent.mkdir(parents=True)
    with duckdb.connect(str(missing)) as conn:
        _create_entry_decisions_table(conn)
        _create_tca_table(conn)

    stats_empty = _collect_live_entry_decision_stats(missing)
    assert stats_empty["present"] is True
    assert stats_empty["total_decisions"] == 0
    assert stats_empty["results_by_origin"] == {}

    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    sb = build_unified_performance_scoreboard(manifests)
    assert sb["live"]["results_by_origin"] == {}


def test_results_by_origin_window_attribution_without_entry_client_order_id(tmp_path: Path) -> None:
    """Standard paper_tca_fills (no entry_client_order_id col) attributes via decision window."""
    live_duck = tmp_path / "paper_lane_live1.duckdb"
    with duckdb.connect(str(live_duck)) as conn:
        _create_entry_decisions_table(conn)
        _create_tca_table(conn)
        conn.executemany(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "cid-w1",
                    "NVDA",
                    "LONG",
                    "OWNER_1SHARE_MICRO_LIVE_FIRST_HINT",
                    "OPERATOR_CONFIRMED",
                    False,
                    "2026-11-30T14:00:00Z",
                    "2026-11-30T14:10:00Z",
                    "PROTECTIVE_STOP",
                ),
                (
                    "cid-w2",
                    "AAPL",
                    "LONG",
                    "ADOPTED_EXTERNAL_POSITION",
                    "OWNER_ADOPTED",
                    True,
                    "2026-11-30T14:00:00Z",
                    "2026-11-30T14:10:00Z",
                    "MANUAL_EXIT",
                ),
            ],
        )
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                (
                    "2026-11-30T14:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "brk-1",
                    "NVDA",
                    "BUY",
                    1.0,
                    130.0,
                    1.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-w1-in",
                ),
                (
                    "2026-11-30T14:09:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "brk-2",
                    "NVDA",
                    "SELL",
                    1.0,
                    134.0,
                    2.0,
                    0.0,
                    3.0,
                    3.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-w1-out",
                ),
                (
                    "2026-11-30T14:02:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "brk-3",
                    "AAPL",
                    "BUY",
                    2.0,
                    200.0,
                    2.0,
                    0.0,
                    4.0,
                    4.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-w2-in",
                ),
                (
                    "2026-11-30T14:08:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "brk-4",
                    "AAPL",
                    "SELL",
                    2.0,
                    198.0,
                    2.0,
                    0.0,
                    6.0,
                    6.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-w2-out",
                ),
            ],
        )

    stats = _collect_live_entry_decision_stats(live_duck)
    by_origin = stats["results_by_origin"]
    assert by_origin["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(4.0)
    assert by_origin["SCANNER_AUTO"]["win_rate"] == pytest.approx(1.0)
    assert by_origin["SCANNER_AUTO"]["profit_factor"] is None
    assert by_origin["SCANNER_AUTO"]["mean_is_bps"] == pytest.approx(2.0)
    assert by_origin["OWNER_ADOPTED"]["realized_pnl_usd"] == pytest.approx(-4.0)
    assert by_origin["OWNER_ADOPTED"]["win_rate"] == pytest.approx(0.0)
    assert by_origin["OWNER_ADOPTED"]["profit_factor"] == pytest.approx(0.0)
    assert by_origin["OWNER_ADOPTED"]["mean_is_bps"] == pytest.approx(5.0)


def test_p1_5_future_decision_overlapping_owners_and_cross_account_isolation(
    tmp_path: Path,
) -> None:
    """P1-5: No future decision credit, no overlapping-owner guess, no cross-account leakage."""
    tca_sql = (
        "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    # (a) Future-only decision: fills at 14:00/14:01, only scanner decision starts at 16:00.
    db_future = tmp_path / "future_only.duckdb"
    with duckdb.connect(str(db_future)) as conn:
        _create_entry_decisions_table(conn)
        _create_tca_table(conn)
        conn.execute(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "cid-future",
                "NVDA",
                "LONG",
                "SCANNER_AUTO",
                "AUTONOMOUS",
                False,
                "2026-11-30T16:00:00Z",
                "2026-11-30T16:15:00Z",
                "PROTECTIVE_STOP",
            ),
        )
        conn.executemany(
            tca_sql,
            [
                (
                    "2026-11-30T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-f1",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-f1",
                ),
                (
                    "2026-11-30T14:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-f2",
                    "NVDA",
                    "SELL",
                    1.0,
                    110.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-f2",
                ),
            ],
        )
    res_future = _collect_live_entry_decision_stats(db_future)["results_by_origin"]
    assert res_future["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert res_future["SCANNER_AUTO"]["lifecycle_count"] == 0
    assert res_future["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(10.0)
    assert res_future["UNKNOWN"]["lifecycle_count"] == 1

    # (b) Two overlapping active decisions with different owners at 14:05 -> UNKNOWN.
    db_overlap = tmp_path / "overlap_owners.duckdb"
    with duckdb.connect(str(db_overlap)) as conn:
        _create_entry_decisions_table(conn)
        _create_tca_table(conn)
        conn.executemany(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "cid-ov-1",
                    "NVDA",
                    "LONG",
                    "SCANNER_AUTO",
                    "AUTONOMOUS",
                    False,
                    "2026-11-30T14:00:00Z",
                    "2026-11-30T14:30:00Z",
                    "PROTECTIVE_STOP",
                ),
                (
                    "cid-ov-2",
                    "NVDA",
                    "LONG",
                    "OWNER_ADOPTED",
                    "OWNER_ADOPTED",
                    True,
                    "2026-11-30T14:02:00Z",
                    "2026-11-30T14:25:00Z",
                    "MANUAL_EXIT",
                ),
            ],
        )
        conn.executemany(
            tca_sql,
            [
                (
                    "2026-11-30T14:05:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-ov-1",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-ov-1",
                ),
                (
                    "2026-11-30T14:10:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-ov-2",
                    "NVDA",
                    "SELL",
                    1.0,
                    108.0,
                    0.0,
                    0.0,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-ov-2",
                ),
            ],
        )
    res_ov = _collect_live_entry_decision_stats(db_overlap)["results_by_origin"]
    assert res_ov["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert res_ov["OWNER_ADOPTED"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert res_ov["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(8.0)

    # (c) Reused symbol and client_order_id across two accounts -> strictly account-scoped.
    db_multi = tmp_path / "multi_account.duckdb"
    with duckdb.connect(str(db_multi)) as conn:
        _create_entry_decisions_table(conn)
        conn.execute("ALTER TABLE paper_entry_decisions ADD COLUMN account VARCHAR")
        _create_tca_table(conn)
        conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN entry_client_order_id VARCHAR")
        conn.executemany(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "cid-shared",
                    "NVDA",
                    "LONG",
                    "SCANNER_AUTO",
                    "AUTONOMOUS",
                    False,
                    "2026-11-30T14:00:00Z",
                    "2026-11-30T14:10:00Z",
                    "PROTECTIVE_STOP",
                    "ALPACA_LIVE1",
                ),
            ],
        )
        tca_sql_ext = (
            "INSERT INTO paper_tca_fills VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql_ext,
            [
                # Account 1 owns cid-shared -> +$15 to SCANNER_AUTO
                (
                    "2026-11-30T14:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-a1-1",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-a1-1",
                    "cid-shared",
                ),
                (
                    "2026-11-30T14:05:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-a1-2",
                    "NVDA",
                    "SELL",
                    1.0,
                    115.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-a1-2",
                    "cid-shared",
                ),
                # Account 2 reuses NVDA + cid-shared (no decision on LIVE2) -> must stay UNKNOWN!
                (
                    "2026-11-30T14:01:00Z",
                    "ALPACA_LIVE2",
                    "LV2",
                    "ord-a2-1",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-a2-1",
                    "cid-shared",
                ),
                (
                    "2026-11-30T14:05:00Z",
                    "ALPACA_LIVE2",
                    "LV2",
                    "ord-a2-2",
                    "NVDA",
                    "SELL",
                    1.0,
                    80.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-a2-2",
                    "cid-shared",
                ),
            ],
        )
    res_multi = _collect_live_entry_decision_stats(db_multi)["results_by_origin"]
    assert res_multi["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(15.0)
    assert res_multi["SCANNER_AUTO"]["lifecycle_count"] == 1
    assert res_multi["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(-20.0)
    assert res_multi["UNKNOWN"]["lifecycle_count"] == 1


def test_p1_6_utc_normalized_fifo_invariance_and_unparseable_legacy_rows(tmp_path: Path) -> None:
    """P1-6: Mixed offsets (-05:00 vs Z), UTC forms, and permutations yield identical FIFO PnL."""
    tca_sql = (
        "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    def _run_variant(
        name: str, fills_rows: Sequence[tuple[object, ...]]
    ) -> dict[str, dict[str, Any]]:
        db_path = tmp_path / f"{name}.duckdb"
        with duckdb.connect(str(db_path)) as conn:
            _create_entry_decisions_table(conn)
            _create_tca_table(conn)
            conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN entry_client_order_id VARCHAR")
            conn.executemany(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        "cid-own",
                        "NVDA",
                        "LONG",
                        "OWNER_ADOPTED",
                        "OWNER_ADOPTED",
                        True,
                        "2026-11-30T14:00:00Z",
                        None,
                        None,
                    ),
                    (
                        "cid-scan",
                        "NVDA",
                        "LONG",
                        "SCANNER_AUTO",
                        "AUTONOMOUS",
                        False,
                        "2026-11-30T14:20:00Z",
                        None,
                        None,
                    ),
                ],
            )
            conn.executemany(tca_sql, fills_rows)
        return _collect_live_entry_decision_stats(db_path)["results_by_origin"]

    # Owner buys $200 at 14:10Z, Scanner buys $100 at 09:30-05:00 (14:30Z), Sell $150 at 15:00Z.
    mixed_rows = [
        (
            "2026-11-30T14:10:00Z",
            "ALPACA_LIVE1",
            "LV1",
            "ord-own",
            "NVDA",
            "BUY",
            1.0,
            200.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-own",
            "cid-own",
        ),
        (
            "2026-11-30T09:30:00-05:00",
            "ALPACA_LIVE1",
            "LV1",
            "ord-scan",
            "NVDA",
            "BUY",
            1.0,
            100.0,
            0.0,
            0.0,
            2.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-scan",
            "cid-scan",
        ),
        (
            "2026-11-30T15:00:00Z",
            "ALPACA_LIVE1",
            "LV1",
            "ord-sell",
            "NVDA",
            "SELL",
            1.0,
            150.0,
            0.0,
            0.0,
            3.0,
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-sell",
            None,
        ),
    ]
    utc_rows = [
        (
            "2026-11-30T14:10:00+00:00",
            *mixed_rows[0][1:],
        ),
        (
            "2026-11-30T14:30:00Z",
            *mixed_rows[1][1:],
        ),
        (
            "2026-11-30T17:00:00+02:00",
            *mixed_rows[2][1:],
        ),
    ]
    permuted_rows = [mixed_rows[2], mixed_rows[1], mixed_rows[0]]

    r_mixed = _run_variant("mixed", mixed_rows)
    r_utc = _run_variant("utc", utc_rows)
    r_perm = _run_variant("permuted", permuted_rows)

    for rep in (r_mixed, r_utc, r_perm):
        assert rep["OWNER_ADOPTED"]["realized_pnl_usd"] == pytest.approx(-50.0)
        assert rep["OWNER_ADOPTED"]["lifecycle_count"] == 1
        assert rep["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)
        assert rep["SCANNER_AUTO"]["open_lifecycle_count"] == 1
    assert r_mixed == r_utc == r_perm

    # Unparseable legacy row must NEVER be assigned to a current owner or corrupt valid FIFO.
    with_legacy = [
        *mixed_rows,
        (
            "not-a-valid-timestamp",
            "ALPACA_LIVE1",
            "LV1",
            "ord-bad",
            "NVDA",
            "BUY",
            5.0,
            10.0,
            0.0,
            0.0,
            None,
            None,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-bad",
            "cid-scan",
        ),
    ]
    r_legacy = _run_variant("legacy", with_legacy)
    assert r_legacy["OWNER_ADOPTED"]["realized_pnl_usd"] == pytest.approx(-50.0)
    assert r_legacy["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert r_legacy["UNKNOWN"]["unparseable_timestamp_fills_count"] == 1
    assert r_legacy["UNKNOWN"]["execution_count"] == 1
    assert r_legacy["UNKNOWN"]["tca_fills_count"] == 0


def test_p2_2_closed_lifecycle_vs_matched_slices_and_tca_coverage(tmp_path: Path) -> None:
    """P2-2: Separate closed lifecycles from execution slices and expose TCA reference coverage."""
    db_path = tmp_path / "p2_2_lifecycle.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        _create_entry_decisions_table(conn)
        _create_tca_table(conn)
        conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN entry_client_order_id VARCHAR")
        conn.execute(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "cid-lc-1",
                "NVDA",
                "LONG",
                "SCANNER_AUTO",
                "AUTONOMOUS",
                False,
                "2026-11-30T14:00:00Z",
                "2026-11-30T14:10:00Z",
                "PROTECTIVE_STOP",
            ),
        )
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                # Buy 2 @ $100 (measured IS = 2.0 bps) + duplicate NULL-exec summary row (ignored)
                (
                    "2026-11-30T14:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    2.0,
                    100.0,
                    0.0,
                    0.0,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-buy-2",
                    "cid-lc-1",
                ),
                (
                    "2026-11-30T14:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    2.0,
                    100.0,
                    0.0,
                    0.0,
                    99.0,
                    99.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    "cid-lc-1",
                ),
                # Sell 1 @ $110 (+$10 slice, measured IS = 4.0 bps)
                (
                    "2026-11-30T14:04:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-sell-1a",
                    "NVDA",
                    "SELL",
                    1.0,
                    110.0,
                    0.0,
                    0.0,
                    4.0,
                    4.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-sell-1a",
                    "cid-lc-1",
                ),
                # Sell 1 @ $90 (-$10 slice, missing reference IS = NULL) -> flat-to-flat net $0
                (
                    "2026-11-30T14:08:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-sell-1b",
                    "NVDA",
                    "SELL",
                    1.0,
                    90.0,
                    0.0,
                    0.0,
                    None,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-sell-1b",
                    "cid-lc-1",
                ),
            ],
        )

    res = _collect_live_entry_decision_stats(db_path)["results_by_origin"]["SCANNER_AUTO"]
    assert res["reporting_unit"] == "CLOSED_LIFECYCLE"
    assert res["lifecycle_count"] == 1
    assert res["trade_count"] == 1
    assert res["roundtrips"] == 1
    assert res["win_count"] == 0
    assert res["loss_count"] == 0
    assert res["breakeven_count"] == 1
    assert res["win_rate"] == pytest.approx(0.0)
    assert res["profit_factor"] is None
    assert res["realized_pnl_usd"] == pytest.approx(0.0)
    assert res["matched_slice_count"] == 2
    assert res["slice_win_count"] == 1
    assert res["slice_loss_count"] == 1
    assert res["execution_count"] == 3
    assert res["tca_fills_count"] == 2
    assert res["tca_missing_reference_count"] == 1
    assert res["tca_coverage_ratio"] == pytest.approx(round(2 / 3, 6))
    assert res["mean_is_bps"] == pytest.approx(3.0)


def test_wave7_p1_5_invalid_close_bound_and_missing_decision_side_fail_closed() -> None:
    """Wave-7 P1-5: Malformed non-null closed_at and missing decision side stay UNKNOWN."""
    from tier0_sota.live import paper_farm as pf
    from tier0_sota.live import performance as perf

    # (a) Malformed non-null closed_at in legacy VARCHAR table cannot be treated as still-open.
    with duckdb.connect(":memory:", config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_entry_decisions (account VARCHAR, client_order_id VARCHAR, "
            "symbol VARCHAR, side VARCHAR, decided_at VARCHAR, closed_at VARCHAR, origin VARCHAR)"
        )
        conn.execute(
            "INSERT INTO paper_entry_decisions VALUES (?,?,?,?,?,?,?)",
            (
                "A",
                "old-1",
                "NVDA",
                "LONG",
                "2026-10-15T13:00:00Z",
                "invalid-legacy",
                "SCANNER_AUTO",
            ),
        )
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DECIMAL(12,4), fill_price DECIMAL(12,2), ts_utc VARCHAR, "
            "broker_order_id VARCHAR, origin VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES ('A','NVDA',?,?,?,?,?,?)",
            [
                ("BUY", 1, 100, "2026-10-15T14:00:00Z", "a", None),
                ("SELL", 1, 110, "2026-10-15T14:02:00Z", "b", None),
            ],
        )
        out_invalid: dict[str, Any] = {}
        perf._read_entry_decision_stats_from_conn(conn, out_invalid)
        res_invalid = out_invalid["results_by_origin"]
        assert res_invalid["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(10.0)
        assert res_invalid["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)

    # (b) Native paper_entry_decisions row with NULL side cannot claim fills.
    with duckdb.connect(":memory:", config={"threads": "1"}) as conn:
        pf._ensure_entry_decisions_table(conn)
        conn.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,decided_at,closed_at,origin) VALUES (?,?,?,?,?,?)",
            ("old-2", "NVDA", None, "2026-10-15T13:00:00Z", None, "SCANNER_AUTO"),
        )
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DECIMAL(12,4), fill_price DECIMAL(12,2), ts_utc VARCHAR, "
            "broker_order_id VARCHAR, origin VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES ('A','NVDA',?,?,?,?,?,?)",
            [
                ("BUY", 1, 100, "2026-10-15T14:00:00Z", "a", None),
                ("SELL", 1, 110, "2026-10-15T14:02:00Z", "b", None),
            ],
        )
        out_noside: dict[str, Any] = {}
        perf._read_entry_decision_stats_from_conn(conn, out_noside)
        res_noside = out_noside["results_by_origin"]
        assert res_noside["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(10.0)
        assert res_noside["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)


def test_wave7_p1_6_and_p2_2_simultaneous_ties_and_multi_lot_close() -> None:
    """Wave-7 P1-6 & P2-2: Opaque IDs never decide PnL; 1 close vs 2 lots counts 2 slices."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    start = "2026-10-15T14:00:00Z"
    middle = "2026-10-15T14:01:00Z"
    end = "2026-10-15T14:02:00Z"

    # P1-6a: Partial close of tied simultaneous entries withholds order-dependent named P&L.
    def _eval_tied(id_one: str, id_two: str) -> dict[str, float]:
        res = _compute_origin_attributed_results(
            (),
            [
                {
                    "account": "A",
                    "symbol": "NVDA",
                    "side": "BUY",
                    "filled_qty": Decimal("1"),
                    "fill_price": Decimal("100"),
                    "ts_utc": start,
                    "broker_order_id": id_one,
                    "origin": "SCANNER_AUTO",
                },
                {
                    "account": "A",
                    "symbol": "NVDA",
                    "side": "BUY",
                    "filled_qty": Decimal("1"),
                    "fill_price": Decimal("200"),
                    "ts_utc": start,
                    "broker_order_id": id_two,
                    "origin": "OWNER_ADOPTED",
                },
                {
                    "account": "A",
                    "symbol": "NVDA",
                    "side": "SELL",
                    "filled_qty": Decimal("1"),
                    "fill_price": Decimal("150"),
                    "ts_utc": end,
                    "broker_order_id": "sell-1",
                    "origin": None,
                },
            ],
        )
        return {k: v["realized_pnl_usd"] for k, v in res.items() if v["realized_pnl_usd"]}

    assert _eval_tied("001", "002") == _eval_tied("002", "001") == {}

    # P1-6b: Uniform full close of tied entries resolves exact order-independent per-origin P&L.
    full_close = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": start,
                "broker_order_id": "zzz",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("200"),
                "ts_utc": start,
                "broker_order_id": "aaa",
                "origin": "OWNER_ADOPTED",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("150"),
                "ts_utc": end,
                "broker_order_id": "sell-all",
                "origin": None,
            },
        ],
    )
    assert full_close["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(50.0)
    assert full_close["OWNER_ADOPTED"]["realized_pnl_usd"] == pytest.approx(-50.0)

    # P2-2: One closing fill matching two distinct FIFO lots counts both slices (1 win, 1 loss).
    multi_lot = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": start,
                "broker_order_id": "first",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("200"),
                "ts_utc": middle,
                "broker_order_id": "second",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("150"),
                "ts_utc": end,
                "broker_order_id": "close",
                "origin": None,
            },
        ],
    )["SCANNER_AUTO"]
    assert (
        multi_lot["matched_slice_count"],
        multi_lot["slice_win_count"],
        multi_lot["slice_loss_count"],
        multi_lot["lifecycle_count"],
        multi_lot["breakeven_count"],
    ) == (2, 1, 1, 1, 1)


def test_r4_p1_10_simultaneous_flat_buy_sell_attributes_known_pnl_to_unknown() -> None:
    """R4 P1 #10: Simultaneous flat BUY/SELL without sequence keeps known +$10 in UNKNOWN."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    ts = "2026-10-15T14:00:00Z"
    res = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": ts,
                "broker_order_id": "b-1",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("110"),
                "ts_utc": ts,
                "broker_order_id": "s-1",
                "origin": "OWNER_MANUAL",
            },
        ],
    )
    assert res["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(10.0)
    assert res["UNKNOWN"]["lifecycle_count"] == 1
    assert res["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert res["OWNER_MANUAL"]["realized_pnl_usd"] == pytest.approx(0.0)


def test_r4_p1_11_simultaneous_same_side_buys_preserve_order_independent_pnl_and_slices() -> None:
    """R4 P1 #11: Order-independent PnL & slices are recognized on partial and multi-price close."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    t0 = "2026-10-15T14:00:00Z"
    t1 = "2026-10-15T14:01:00Z"
    t2 = "2026-10-15T14:02:00Z"

    # (a) Two simultaneous 1-share buys at $100 from different origins + 1 sell at $115 -> +$15.
    partial = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "b-1",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "b-2",
                "origin": "OWNER_ADOPTED",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("115"),
                "ts_utc": t1,
                "broker_order_id": "s-1",
                "origin": None,
            },
        ],
    )
    assert partial["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(15.0)
    assert partial["UNKNOWN"]["matched_slice_count"] == 1
    assert partial["UNKNOWN"]["slice_win_count"] == 1
    assert partial["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert partial["OWNER_ADOPTED"]["realized_pnl_usd"] == pytest.approx(0.0)

    # (b) Two simultaneous buys ($95 & $105) closed at $110 and $120 -> +$30 and 2 winning slices.
    full_diff = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("95"),
                "ts_utc": t0,
                "broker_order_id": "b-1",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("105"),
                "ts_utc": t0,
                "broker_order_id": "b-2",
                "origin": "OWNER_ADOPTED",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("110"),
                "ts_utc": t1,
                "broker_order_id": "s-1",
                "origin": None,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("120"),
                "ts_utc": t2,
                "broker_order_id": "s-2",
                "origin": None,
            },
        ],
    )
    assert full_diff["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(30.0)
    assert full_diff["UNKNOWN"]["matched_slice_count"] == 2
    assert full_diff["UNKNOWN"]["slice_win_count"] == 2


def test_r4_p1_12_non_finite_fills_tracked_explicitly_without_attributing_pnl() -> None:
    """R4 P1 #12: NaN price and Inf qty fills are counted & flagged incomplete under UNKNOWN."""
    from tier0_sota.live import performance as perf

    with duckdb.connect(":memory:", config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES ('A','NVDA','BUY',?,?,?,?)",
            [
                (1.0, 100.0, "2026-10-15T14:00:00Z", "ok-1"),
                (1.0, float("nan"), "2026-10-15T14:01:00Z", "bad-nan"),
                (float("inf"), 100.0, "2026-10-15T14:02:00Z", "bad-inf"),
            ],
        )
        out: dict[str, Any] = {}
        perf._read_entry_decision_stats_from_conn(conn, out)
        unk = out["results_by_origin"]["UNKNOWN"]
        assert unk["execution_count"] == 3
        assert unk["invalid_economic_fills_count"] == 2
        assert unk["excluded_fills_count"] == 2
        assert unk["excluded_fill_reasons"] == {"NON_FINITE_PRICE": 1, "NON_FINITE_QTY": 1}
        assert unk["economics_complete"] is False
        assert unk["realized_pnl_usd"] == pytest.approx(0.0)
        assert out["excluded_fills_count"] == 2
        assert out["economics_complete"] is False


def test_r4_p1_13_incomplete_detail_vs_summary_keeps_unified_overall_and_origin_pnl(
    tmp_path: Path,
) -> None:
    """R4 P1 #13: 2-share summary + 1-share detail reconciles to unified +$20 overall & origin."""
    manifests = tmp_path / "manifests"
    live_manifests = tmp_path / "live" / "manifests"
    manifests.mkdir(parents=True)
    live_manifests.mkdir(parents=True)
    live_duck = live_manifests / "paper_lane_live1.duckdb"

    with duckdb.connect(str(live_duck), config={"threads": "1"}) as conn:
        _create_tca_table(conn)
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                # 2-share summary (execution_id=NULL)
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    2.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                ),
                # Incomplete 1-share execution detail for the same order
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-partial-1",
                ),
                # 2-share sale at $110 -> unified +$20.00, zero open lifecycles
                (
                    "2026-10-15T14:05:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-sell-2",
                    "NVDA",
                    "SELL",
                    2.0,
                    110.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-sell-2",
                ),
            ],
        )

    manifest = build_live_lane_performance_manifest(manifests, live_manifest_dir=live_manifests)
    assert manifest["live_summary"]["realized_pnl_usd"] == pytest.approx(20.0)
    unk = manifest["live_summary"]["results_by_origin"]["UNKNOWN"]
    assert unk["realized_pnl_usd"] == pytest.approx(20.0)
    assert unk["lifecycle_count"] == 1
    assert unk["open_lifecycle_count"] == 0


def test_r4_p1_14_active_duckdb_writer_with_wal_reads_committed_rows(tmp_path: Path) -> None:
    """R4 P1 #14: Active writer with uncheckpointed WAL still returns committed attribution."""
    manifests = tmp_path / "manifests"
    live_manifests = tmp_path / "live" / "manifests"
    manifests.mkdir(parents=True)
    live_manifests.mkdir(parents=True)
    live_duck = live_manifests / "paper_lane_live1.duckdb"

    writer = duckdb.connect(str(live_duck), config={"threads": "1"})
    try:
        _create_entry_decisions_table(writer)
        _create_tca_table(writer)
        writer.execute("ALTER TABLE paper_tca_fills ADD COLUMN entry_client_order_id VARCHAR")
        writer.execute("CHECKPOINT")

        # Commit rows into WAL while keeping writer open.
        writer.execute(
            "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "cid-wal-1",
                "NVDA",
                "LONG",
                "SCANNER_AUTO",
                "AUTONOMOUS",
                False,
                "2026-10-15T13:59:00Z",
                "2026-10-15T14:05:00Z",
                "PROTECTIVE_STOP",
            ),
        )
        writer.executemany(
            "INSERT INTO paper_tca_fills VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-w1",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-w1",
                    "cid-wal-1",
                ),
                (
                    "2026-10-15T14:05:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-w2",
                    "NVDA",
                    "SELL",
                    1.0,
                    110.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-w2",
                    "cid-wal-1",
                ),
            ],
        )
        assert live_duck.with_name(f"{live_duck.name}.wal").is_file()

        stats = _collect_live_entry_decision_stats(live_duck)
        assert stats["present"] is True
        assert stats["snapshot_available"] is True
        assert stats["results_by_origin"]["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(10.0)

        manifest = build_live_lane_performance_manifest(manifests, live_manifest_dir=live_manifests)
        assert manifest["live_summary"]["realized_pnl_usd"] == pytest.approx(10.0)
        assert manifest["live_summary"]["results_by_origin"]["SCANNER_AUTO"][
            "realized_pnl_usd"
        ] == pytest.approx(10.0)
    finally:
        writer.close()

    # Corrupt/unreadable DuckDB must report explicit unavailability, never present=True & empty.
    corrupt_db = tmp_path / "corrupt.duckdb"
    corrupt_db.write_bytes(b"not-a-duckdb-file")
    bad = _collect_live_entry_decision_stats(corrupt_db)
    assert bad["present"] is False
    assert bad["snapshot_available"] is False
    assert bad["unavailable_reason"]


def test_r5_f5_unequal_mixed_simultaneous_group_reconciles_full_pnl_on_flat(
    tmp_path: Path,
) -> None:
    """R5 F5: BUY 100 + BUY 120 + SELL 150 at t0, then SELL 130 at t1 -> +$60 overall & origin."""
    manifests = tmp_path / "manifests"
    live_manifests = tmp_path / "live" / "manifests"
    manifests.mkdir(parents=True)
    live_manifests.mkdir(parents=True)
    live_duck = live_manifests / "paper_lane_live1.duckdb"

    with duckdb.connect(str(live_duck), config={"threads": "1"}) as conn:
        _create_tca_table(conn)
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-1",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-1",
                ),
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-2",
                    "NVDA",
                    "BUY",
                    1.0,
                    120.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-2",
                ),
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-3",
                    "NVDA",
                    "SELL",
                    1.0,
                    150.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-3",
                ),
                (
                    "2026-10-15T14:01:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-4",
                    "NVDA",
                    "SELL",
                    1.0,
                    130.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-4",
                ),
            ],
        )

    manifest = build_live_lane_performance_manifest(manifests, live_manifest_dir=live_manifests)
    assert manifest["live_summary"]["realized_pnl_usd"] == pytest.approx(60.0)
    unk = manifest["live_summary"]["results_by_origin"]["UNKNOWN"]
    assert unk["realized_pnl_usd"] == pytest.approx(60.0)
    assert unk["matched_slice_count"] == 2
    assert unk["slice_win_count"] == 2
    assert unk["open_lifecycle_count"] == 0


def test_r5_f6_single_full_close_of_equal_cost_tied_lots_preserves_owners_and_slices() -> None:
    """R5 F6: Tied $100 buys for SCANNER_AUTO & OWNER_MANUAL closed in SELL 2 @ $115 -> +$15 ea."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    t0 = "2026-10-15T14:00:00Z"
    t1 = "2026-10-15T14:02:00Z"
    res = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "b-1",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "b-2",
                "origin": "OWNER_MANUAL",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("115"),
                "ts_utc": t1,
                "broker_order_id": "s-all",
                "origin": None,
            },
        ],
    )
    assert res["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(15.0)
    assert res["SCANNER_AUTO"]["matched_slice_count"] == 1
    assert res["SCANNER_AUTO"]["slice_win_count"] == 1
    assert res["SCANNER_AUTO"]["lifecycle_count"] == 1
    assert res["OWNER_MANUAL"]["realized_pnl_usd"] == pytest.approx(15.0)
    assert res["OWNER_MANUAL"]["matched_slice_count"] == 1
    assert res["OWNER_MANUAL"]["slice_win_count"] == 1
    assert res["OWNER_MANUAL"]["lifecycle_count"] == 1
    assert res.get("UNKNOWN", {}).get("realized_pnl_usd", 0.0) == pytest.approx(0.0)


def test_r5_f7_and_f9_non_finite_manifest_and_discarded_partial_shortfall(
    tmp_path: Path,
) -> None:
    """R5 F7 & F9: Non-finite legacy fills publish cleanly; discarded partial excluded from IS."""
    # F7: DOUBLE TCA table with NaN price and +Inf qty publishes manifest with diagnostics.
    m1 = tmp_path / "m1" / "manifests"
    l1 = tmp_path / "m1" / "live" / "manifests"
    m1.mkdir(parents=True)
    l1.mkdir(parents=True)
    with duckdb.connect(str(l1 / "paper_lane_live1.duckdb"), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR, "
            "implementation_shortfall_bps DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES ('ALPACA_LIVE1','NVDA',?,?,?,?,?,?)",
            [
                ("BUY", 1.0, 100.0, "2026-10-15T14:00:00Z", "ok-1", 1.0),
                ("SELL", 1.0, float("nan"), "2026-10-15T14:01:00Z", "bad-nan", 1.0),
                ("SELL", float("inf"), 105.0, "2026-10-15T14:02:00Z", "bad-inf", 1.0),
            ],
        )
    man_f7 = build_live_lane_performance_manifest(m1, live_manifest_dir=l1)
    assert man_f7["live_summary"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert man_f7["live_summary"]["excluded_fills_count"] == 2
    assert man_f7["live_summary"]["excluded_fill_reasons"] == {
        "NON_FINITE_PRICE": 1,
        "NON_FINITE_QTY": 1,
    }
    assert man_f7["live_summary"]["economics_complete"] is False
    assert man_f7["fifo_attribution"]["excluded_fills_count"] == 2
    assert man_f7["entry_decision_lifecycle"]["excluded_fills_count"] == 2

    # F9: Discarded 1-share partial detail (10 bps) must NOT pollute overall mean_is_bps (1 bps).
    m2 = tmp_path / "m2" / "manifests"
    l2 = tmp_path / "m2" / "live" / "manifests"
    m2.mkdir(parents=True)
    l2.mkdir(parents=True)
    with duckdb.connect(str(l2 / "paper_lane_live1.duckdb"), config={"threads": "1"}) as conn:
        _create_tca_table(conn)
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    2.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                ),
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    10.0,
                    10.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-partial-1",
                ),
                (
                    "2026-10-15T14:05:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-sell-2",
                    "NVDA",
                    "SELL",
                    2.0,
                    110.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-sell-2",
                ),
            ],
        )
    man_f9 = build_live_lane_performance_manifest(m2, live_manifest_dir=l2)
    assert man_f9["live_summary"]["tca_fills_count"] == 2
    assert man_f9["live_summary"]["mean_is_bps"] == pytest.approx(1.0)
    assert man_f9["live_summary"]["results_by_origin"]["UNKNOWN"]["mean_is_bps"] == pytest.approx(
        1.0
    )


def test_r6_codex_r3_finding_6_open_mixed_simultaneous_tie_order_independent_and_incomplete(
    tmp_path: Path,
) -> None:
    """R6 (Codex R3 #6): Open BUY 100+120 & SELL 150 at t0 is order-independent & incomplete."""
    rows_fwd = [
        (
            "2026-10-15T14:00:00Z",
            "ALPACA_LIVE1",
            "LV1",
            "ord-1",
            "NVDA",
            "BUY",
            1.0,
            100.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-1",
        ),
        (
            "2026-10-15T14:00:00Z",
            "ALPACA_LIVE1",
            "LV1",
            "ord-2",
            "NVDA",
            "BUY",
            1.0,
            120.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-2",
        ),
        (
            "2026-10-15T14:00:00Z",
            "ALPACA_LIVE1",
            "LV1",
            "ord-3",
            "NVDA",
            "SELL",
            1.0,
            150.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "ex-3",
        ),
    ]
    rows_rev = [rows_fwd[1], rows_fwd[0], rows_fwd[2]]

    manifests_out: list[dict[str, Any]] = []
    for label, rows in (("fwd", rows_fwd), ("rev", rows_rev)):
        m_dir = tmp_path / label / "manifests"
        l_dir = tmp_path / label / "live" / "manifests"
        m_dir.mkdir(parents=True)
        l_dir.mkdir(parents=True)
        with duckdb.connect(
            str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}
        ) as conn:
            _create_tca_table(conn)
            tca_sql = (
                "INSERT INTO paper_tca_fills VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            conn.executemany(tca_sql, rows)
        manifests_out.append(build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir))

    for man in manifests_out:
        assert man["live_summary"]["realized_pnl_usd"] == pytest.approx(0.0)
        assert man["live_summary"]["economics_complete"] is False
        assert man["live_summary"]["unresolved_ambiguous_ties_count"] == 1
        assert man["fifo_attribution"]["realized_pnl_usd"] == pytest.approx(0.0)
        assert man["fifo_attribution"]["economics_complete"] is False
        assert man["fifo_attribution"]["unresolved_ambiguous_ties_count"] == 1
        unk = man["live_summary"]["results_by_origin"]["UNKNOWN"]
        assert unk["realized_pnl_usd"] == pytest.approx(0.0)
        assert unk["economics_complete"] is False
        assert unk["unresolved_ambiguous_ties_count"] == 1


def test_r6_codex_r3_finding_7_split_uniform_closes_exact_slices_and_no_phantom_unknown() -> None:
    """R6 (Codex R3 #7): Two 2-sh $100 buys + four 1-sh $115 sells -> 2 slices ea & 0 UNKNOWN."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    t0 = "2026-10-15T14:00:00Z"
    res = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "b-1",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "b-2",
                "origin": "OWNER_MANUAL",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("115"),
                "ts_utc": "2026-10-15T14:01:00Z",
                "broker_order_id": "s-1",
                "origin": None,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("115"),
                "ts_utc": "2026-10-15T14:02:00Z",
                "broker_order_id": "s-2",
                "origin": None,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("115"),
                "ts_utc": "2026-10-15T14:03:00Z",
                "broker_order_id": "s-3",
                "origin": None,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("115"),
                "ts_utc": "2026-10-15T14:04:00Z",
                "broker_order_id": "s-4",
                "origin": None,
            },
        ],
    )
    for owner in ("SCANNER_AUTO", "OWNER_MANUAL"):
        assert res[owner]["realized_pnl_usd"] == pytest.approx(30.0)
        assert res[owner]["matched_slice_count"] == 2
        assert res[owner]["slice_win_count"] == 2
        assert res[owner]["slice_loss_count"] == 0
        assert res[owner]["lifecycle_count"] == 1
        assert res[owner]["win_count"] == 1
    unk = res["UNKNOWN"]
    assert unk["realized_pnl_usd"] == pytest.approx(0.0)
    assert unk["lifecycle_count"] == 0
    assert unk["win_count"] == 0
    assert unk["loss_count"] == 0
    assert unk["matched_slice_count"] == 0


def test_r6_codex_r3_finding_8_unparseable_timestamp_excluded_overall_and_merged(
    tmp_path: Path,
) -> None:
    """R6 (Codex R3 #8): Unparseable ts_utc excluded in overall FIFO & merged with NaN reasons."""
    m_dir = tmp_path / "manifests"
    l_dir = tmp_path / "live" / "manifests"
    m_dir.mkdir(parents=True)
    l_dir.mkdir(parents=True)
    with duckdb.connect(str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR, "
            "implementation_shortfall_bps DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES ('ALPACA_LIVE1','NVDA',?,?,?,?,?,?)",
            [
                ("BUY", 1.0, 100.0, "2026-10-15T14:00:00Z", "ok-buy", 1.0),
                ("SELL", 1.0, 160.0, "bad-date", "bad-ts", 1.0),
                ("SELL", 1.0, float("nan"), "2026-10-15T14:02:00Z", "bad-nan", 1.0),
            ],
        )

    man = build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)
    assert man["live_summary"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert man["fifo_attribution"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert man["live_summary"]["excluded_fills_count"] == 2
    assert man["live_summary"]["excluded_fill_reasons"] == {
        "NON_FINITE_PRICE": 1,
        "UNPARSEABLE_TIMESTAMP": 1,
    }
    assert man["fifo_attribution"]["excluded_fill_reasons"] == {
        "NON_FINITE_PRICE": 1,
        "UNPARSEABLE_TIMESTAMP": 1,
    }
    assert man["live_summary"]["economics_complete"] is False


def test_r6_codex_r3_finding_9_null_fill_price_tca_metrics_no_typeerror(tmp_path: Path) -> None:
    """R6 (Codex R3 #9): PaperPerformanceAggregator handles NULL fill_price without TypeError."""
    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True)
    with duckdb.connect(str(m_dir / "paper_lane_pa1.duckdb"), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR, "
            "implementation_shortfall_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO paper_tca_fills VALUES ('ALPACA_PA1','NVDA','BUY',1.0,NULL,"
            "'2026-10-15T14:00:00Z','ord-null-px',2.0)"
        )

    agg = PaperPerformanceAggregator(manifest_dir=m_dir)
    metrics = agg.collect_lane_metrics("ALPACA_PA1")
    assert isinstance(metrics, dict)
    assert metrics["tca_fills_count"] == 1
    assert metrics["mean_is_bps"] == pytest.approx(2.0)


def test_r6_codex_r3_finding_10_unavailable_ledger_not_present_or_complete(tmp_path: Path) -> None:
    """R6 (Codex R3 #10): Missing or corrupt live DuckDB must set present=False & complete=False."""
    for mode in ("missing", "corrupt"):
        m_dir = tmp_path / mode / "manifests"
        l_dir = tmp_path / mode / "live" / "manifests"
        m_dir.mkdir(parents=True)
        l_dir.mkdir(parents=True)
        (m_dir / "live_account_tier1_telemetry_manifest.json").write_text(
            json.dumps({"account": {"equity": 10000.0, "cash": 10000.0}}),
            encoding="utf-8",
        )
        if mode == "corrupt":
            (l_dir / "paper_lane_live1.duckdb").write_bytes(b"not-a-valid-duckdb-file")

        man = build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)
        ls = man["live_summary"]
        assert ls["present"] is False
        assert ls["telemetry_present"] is True
        assert ls["snapshot_available"] is False
        assert ls["economics_complete"] is False
        assert isinstance(ls["unavailable_reason"], str) and ls["unavailable_reason"]
        assert man["fifo_attribution"]["present"] is False
        assert man["fifo_attribution"]["economics_complete"] is False
        assert man["entry_decision_lifecycle"]["present"] is False
        assert man["entry_decision_lifecycle"]["economics_complete"] is False


def test_r6_codex_r3_finding_11_p2_missing_shortfall_references_return_null(
    tmp_path: Path,
) -> None:
    """R6 (Codex R3 #11 P2): Zero canonical IS references report None (not 0.0) overall & origin."""
    m_dir = tmp_path / "manifests"
    l_dir = tmp_path / "live" / "manifests"
    m_dir.mkdir(parents=True)
    l_dir.mkdir(parents=True)
    with duckdb.connect(str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}) as conn:
        _create_tca_table(conn)
        tca_sql = (
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.executemany(
            tca_sql,
            [
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    2.0,
                    100.0,
                    0.0,
                    0.0,
                    None,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                ),
                (
                    "2026-10-15T14:00:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-buy-2",
                    "NVDA",
                    "BUY",
                    1.0,
                    100.0,
                    0.0,
                    0.0,
                    10.0,
                    10.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-partial-1",
                ),
                (
                    "2026-10-15T14:05:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    "ord-sell-2",
                    "NVDA",
                    "SELL",
                    2.0,
                    110.0,
                    0.0,
                    0.0,
                    None,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "ex-sell-2",
                ),
            ],
        )

    man = build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)
    assert man["live_summary"]["tca_fills_count"] == 2
    assert man["live_summary"]["tca_reference_fills_count"] == 0
    assert man["live_summary"]["mean_is_bps"] is None
    assert man["fifo_attribution"]["mean_is_bps"] is None
    assert man["live_summary"]["results_by_origin"]["UNKNOWN"]["mean_is_bps"] is None


def test_r7_codex_r4_f4_tied_sales_crossing_flat_withhold_ambiguous_pnl_and_reconcile(
    tmp_path: Path,
) -> None:
    """R7 (Codex R4 F4): Long 1@$100 + tied sells @$90 & @$130 withhold PnL until flat."""
    buy_open = (
        "2026-10-15T14:00:00Z",
        "ALPACA_LIVE1",
        "LV1",
        "ord-b1",
        "NVDA",
        "BUY",
        1.0,
        100.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        "ex-b1",
    )
    sell_90 = (
        "2026-10-15T14:01:00Z",
        "ALPACA_LIVE1",
        "LV1",
        "ord-s1",
        "NVDA",
        "SELL",
        1.0,
        90.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        "ex-s1",
    )
    sell_130 = (
        "2026-10-15T14:01:00Z",
        "ALPACA_LIVE1",
        "LV1",
        "ord-s2",
        "NVDA",
        "SELL",
        1.0,
        130.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        "ex-s2",
    )
    cover_110 = (
        "2026-10-15T14:02:00Z",
        "ALPACA_LIVE1",
        "LV1",
        "ord-c1",
        "NVDA",
        "BUY",
        1.0,
        110.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        "ex-c1",
    )
    tca_sql = (
        "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    # (a) Unresolved crossing across both insertion orders: $0 realized, incomplete, 1 unresolved.
    for label, rows in (
        ("fwd", [buy_open, sell_90, sell_130]),
        ("rev", [buy_open, sell_130, sell_90]),
    ):
        m_dir = tmp_path / f"open_{label}" / "manifests"
        l_dir = tmp_path / f"open_{label}" / "live" / "manifests"
        m_dir.mkdir(parents=True)
        l_dir.mkdir(parents=True)
        with duckdb.connect(
            str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}
        ) as conn:
            _create_tca_table(conn)
            conn.executemany(tca_sql, rows)
        man = build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)
        assert man["live_summary"]["realized_pnl_usd"] == pytest.approx(0.0)
        assert man["live_summary"]["unresolved_ambiguous_ties_count"] == 1
        assert man["live_summary"]["economics_complete"] is False
        assert man["fifo_attribution"]["realized_pnl_usd"] == pytest.approx(0.0)
        assert man["fifo_attribution"]["unresolved_ambiguous_ties_count"] == 1
        assert man["fifo_attribution"]["economics_complete"] is False
        unk = man["live_summary"]["results_by_origin"]["UNKNOWN"]
        assert unk["realized_pnl_usd"] == pytest.approx(0.0)
        assert unk["unresolved_ambiguous_ties_count"] == 1
        assert unk["economics_complete"] is False

    # (b) Subsequent cover at $110 reconciles exact +$10 total PnL in both insertion orders.
    for label, rows in (
        ("fwd", [buy_open, sell_90, sell_130, cover_110]),
        ("rev", [buy_open, sell_130, sell_90, cover_110]),
    ):
        m_dir = tmp_path / f"flat_{label}" / "manifests"
        l_dir = tmp_path / f"flat_{label}" / "live" / "manifests"
        m_dir.mkdir(parents=True)
        l_dir.mkdir(parents=True)
        with duckdb.connect(
            str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}
        ) as conn:
            _create_tca_table(conn)
            conn.executemany(tca_sql, rows)
        man = build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)
        assert man["live_summary"]["realized_pnl_usd"] == pytest.approx(10.0)
        assert man["live_summary"]["unresolved_ambiguous_ties_count"] == 0
        assert man["live_summary"]["economics_complete"] is True
        assert man["live_summary"]["results_by_origin"]["UNKNOWN"]["realized_pnl_usd"] == (
            pytest.approx(10.0)
        )


def test_r7_codex_r4_f5_seven_lot_uniform_close_preserves_exact_slices_and_uncertainty() -> None:
    """R7 (Codex R4 F5): 7 tied 2-sh buys + 14 1-sh sells -> 8 & 6 exact winning slices."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    t0 = "2026-10-15T14:00:00Z"
    buys = [
        {
            "account": "A",
            "symbol": "NVDA",
            "side": "BUY",
            "filled_qty": Decimal("2"),
            "fill_price": Decimal("100"),
            "ts_utc": t0,
            "broker_order_id": f"b-{idx}",
            "origin": "SCANNER_AUTO" if idx % 2 == 0 else "OWNER_MANUAL",
        }
        for idx in range(7)
    ]
    sells = [
        {
            "account": "A",
            "symbol": "NVDA",
            "side": "SELL",
            "filled_qty": Decimal("1"),
            "fill_price": Decimal("115"),
            "ts_utc": f"2026-10-15T14:{idx + 1:02d}:00Z",
            "broker_order_id": f"s-{idx}",
            "origin": None,
        }
        for idx in range(14)
    ]
    res = _compute_origin_attributed_results((), buys + sells)
    assert res["SCANNER_AUTO"]["realized_pnl_usd"] == pytest.approx(120.0)
    assert res["SCANNER_AUTO"]["matched_slice_count"] == 8
    assert res["SCANNER_AUTO"]["slice_win_count"] == 8
    assert res["SCANNER_AUTO"]["slice_counts_indeterminate"] is False
    assert res["OWNER_MANUAL"]["realized_pnl_usd"] == pytest.approx(90.0)
    assert res["OWNER_MANUAL"]["matched_slice_count"] == 6
    assert res["OWNER_MANUAL"]["slice_win_count"] == 6
    assert res["OWNER_MANUAL"]["slice_counts_indeterminate"] is False
    assert res["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert res["UNKNOWN"]["matched_slice_count"] == 0
    assert res["UNKNOWN"]["lifecycle_count"] == 0

    # Non-invariant lot/close boundary (2-sh + 1-sh closed by 1-sh + 2-sh) flags uncertainty.
    unc = _compute_origin_attributed_results(
        (),
        [
            {
                "account": "A",
                "symbol": "AMD",
                "side": "BUY",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "u-b1",
                "origin": "SCANNER_AUTO",
            },
            {
                "account": "A",
                "symbol": "AMD",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
                "broker_order_id": "u-b2",
                "origin": "OWNER_MANUAL",
            },
            {
                "account": "A",
                "symbol": "AMD",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("115"),
                "ts_utc": "2026-10-15T14:01:00Z",
                "broker_order_id": "u-s1",
                "origin": None,
            },
            {
                "account": "A",
                "symbol": "AMD",
                "side": "SELL",
                "filled_qty": Decimal("2"),
                "fill_price": Decimal("115"),
                "ts_utc": "2026-10-15T14:02:00Z",
                "broker_order_id": "u-s2",
                "origin": None,
            },
        ],
    )
    assert unc["SCANNER_AUTO"]["slice_counts_indeterminate"] is True
    assert unc["SCANNER_AUTO"]["indeterminate_slice_groups_count"] == 1


def test_r7_codex_r4_f6_missing_legacy_qty_column_excluded_consistently(tmp_path: Path) -> None:
    """R7 (Codex R4 F6): Legacy paper_tca_fills without filled_qty never fabricates qty=1 PnL."""
    m_dir = tmp_path / "manifests"
    l_dir = tmp_path / "live" / "manifests"
    m_dir.mkdir(parents=True)
    l_dir.mkdir(parents=True)
    with duckdb.connect(str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills "
            "(symbol VARCHAR, side VARCHAR, fill_price DOUBLE, ts_utc VARCHAR)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?)",
            [
                ("NVDA", "BUY", 100.0, "2026-10-15T14:00:00Z"),
                ("NVDA", "SELL", 160.0, "2026-10-15T14:01:00Z"),
            ],
        )

    man = build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)
    assert man["fifo_attribution"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert man["fifo_attribution"]["excluded_fills_count"] == 2
    assert man["fifo_attribution"]["excluded_fill_reasons"] == {"INVALID_QTY": 2}
    assert man["fifo_attribution"]["economics_complete"] is False
    assert man["live_summary"]["realized_pnl_usd"] == pytest.approx(0.0)
    assert man["live_summary"]["excluded_fills_count"] == 2
    assert man["live_summary"]["excluded_fill_reasons"] == {"INVALID_QTY": 2}
    assert man["live_summary"]["economics_complete"] is False
    unk = man["live_summary"]["results_by_origin"]["UNKNOWN"]
    assert unk["realized_pnl_usd"] == pytest.approx(0.0)
    assert unk["excluded_fills_count"] == 2
    assert unk["excluded_fill_reasons"] == {"INVALID_QTY": 2}


def test_r7_codex_r4_f7_settled_tie_group_preserves_closing_boundaries_and_indeterminate() -> None:
    """R7 (Codex R4 F7): Deferred tie settlement keeps closing boundaries & invariant stats."""
    t0 = "2026-10-15T14:00:00Z"
    # (a) Simultaneous $100/$120 buys + two $150 closes -> 2 wins averaging $40, complete.
    rep_a = compute_fifo_roundtrip_attribution(
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("100"),
                "ts_utc": t0,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("120"),
                "ts_utc": t0,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("150"),
                "ts_utc": "2026-10-15T14:01:00Z",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("150"),
                "ts_utc": "2026-10-15T14:02:00Z",
            },
        ]
    )
    assert rep_a["roundtrips"] == 2
    assert rep_a["win_count"] == 2
    assert rep_a["loss_count"] == 0
    assert rep_a["win_rate"] == pytest.approx(1.0)
    assert rep_a["realized_pnl_usd"] == pytest.approx(80.0)
    assert rep_a["avg_win_usd"] == pytest.approx(40.0)
    assert rep_a["expectancy_usd"] == pytest.approx(40.0)
    assert rep_a["indeterminate_trade_metrics"] == []
    assert rep_a["economics_complete"] is True

    # (b) Simultaneous $98/$102 buys + $150/$50 closes -> 1 win, 1 loss, PF=1.0, avg_win/loss None.
    rep_b = compute_fifo_roundtrip_attribution(
        [
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("98"),
                "ts_utc": t0,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "BUY",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("102"),
                "ts_utc": t0,
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("150"),
                "ts_utc": "2026-10-15T14:01:00Z",
            },
            {
                "account": "A",
                "symbol": "NVDA",
                "side": "SELL",
                "filled_qty": Decimal("1"),
                "fill_price": Decimal("50"),
                "ts_utc": "2026-10-15T14:02:00Z",
            },
        ]
    )
    assert rep_b["roundtrips"] == 2
    assert rep_b["win_count"] == 1
    assert rep_b["loss_count"] == 1
    assert rep_b["win_rate"] == pytest.approx(0.5)
    assert rep_b["profit_factor"] == pytest.approx(1.0)
    assert rep_b["realized_pnl_usd"] == pytest.approx(0.0)
    assert rep_b["avg_win_usd"] is None
    assert rep_b["avg_loss_usd"] is None
    assert rep_b["indeterminate_trade_metrics"] == ["avg_loss_usd", "avg_win_usd"]


def test_r7_codex_r4_f8_and_f9_malformed_event_seq_and_pa1_exclusion_diagnostics(
    tmp_path: Path,
) -> None:
    """R7 (Codex R4 F8 & F9): '--1' event_seq never raises & PA1 exposes exclusion diagnostics."""
    # F8: Simultaneous valid PA1 buys with malformed event_seq "--1" and "2".
    m1 = tmp_path / "f8" / "manifests"
    m1.mkdir(parents=True)
    with duckdb.connect(str(m1 / "paper_lane_pa1.duckdb"), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR, "
            "event_seq VARCHAR, implementation_shortfall_bps DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES ('ALPACA_PA1','NVDA','BUY',1.0,?,?,?, ?,1.0)",
            [
                (100.0, "2026-10-15T14:00:00Z", "ord-1", "--1"),
                (110.0, "2026-10-15T14:00:00Z", "ord-2", "2"),
            ],
        )
    agg_f8 = PaperPerformanceAggregator(manifest_dir=m1)
    pa1_f8 = agg_f8.collect_lane_metrics("ALPACA_PA1")
    assert pa1_f8["tca_fills_count"] == 2
    assert pa1_f8["malformed_sequence_fills_count"] == 1
    assert pa1_f8["economics_complete"] is True

    # F9: PA1 NULL fill_price exposes excluded_fills_count, reasons, and economics_complete=False.
    m2 = tmp_path / "f9" / "manifests"
    m2.mkdir(parents=True)
    with duckdb.connect(str(m2 / "paper_lane_pa1.duckdb"), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR, "
            "implementation_shortfall_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO paper_tca_fills VALUES ('ALPACA_PA1','NVDA','BUY',1.0,NULL,"
            "'2026-10-15T14:00:00Z','ord-null-px',2.0)"
        )
    agg_f9 = PaperPerformanceAggregator(manifest_dir=m2)
    pa1_f9 = agg_f9.collect_lane_metrics("ALPACA_PA1")
    assert pa1_f9["tca_fills_count"] == 1
    assert pa1_f9["mean_is_bps"] == pytest.approx(2.0)
    assert pa1_f9["excluded_fills_count"] == 1
    assert pa1_f9["excluded_fill_reasons"] == {"INVALID_PRICE": 1}
    assert pa1_f9["economics_complete"] is False
    # Also confirm multi-lane aggregate() succeeds cleanly with heterogeneous exclusion dicts.
    agg_doc = agg_f9.aggregate(accounts=("ALPACA_PA1", "ALPACA_PA2"))
    assert agg_doc["per_lane"]["ALPACA_PA1"]["excluded_fills_count"] == 1
    assert agg_doc["per_lane"]["ALPACA_PA2"]["excluded_fills_count"] == 0


# --------------------------------------------------------------------------------------------
# R8 (Codex R5 findings 3, 4, 5): one invariant for fills that share a timestamp and carry no
# ``event_seq`` -- publish only what is identical under EVERY causal ordering of those fills,
# withhold the rest with the incompleteness signalling, and never withhold what all agree on.
#
# Oracle: the same fills are rebuilt with explicit unique ``event_seq`` values for every causal
# ordering of each tied timestamp (forward and reverse are the first and last; a two-fill tie has
# no others). A figure every explicit ordering agrees on must be published, unflagged, by the
# no-sequence ledger; a figure they disagree on must not be published as a complete figure.
# --------------------------------------------------------------------------------------------
_R8_SCN = "SCANNER_AUTO"
_R8_MAN = "OPERATOR_CONFIRMED"
_R8_TCA_SQL = (
    "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_R8_TRADE_FIGS: tuple[str, ...] = (
    "roundtrips",
    "win_count",
    "loss_count",
    "win_rate",
    "profit_factor",
    "avg_win_usd",
    "avg_loss_usd",
    "expectancy_usd",
)
_R8_ORIGIN_SUM_FIGS: tuple[str, ...] = (
    "realized_pnl_usd",
    "lifecycle_count",
    "win_count",
    "loss_count",
    "breakeven_count",
    "matched_slice_count",
    "slice_win_count",
    "slice_loss_count",
    "execution_count",
    "open_lifecycle_count",
)
_R8_ORIGIN_RATIO_FIGS: tuple[str, ...] = ("win_rate", "profit_factor")

_R8Fill = tuple[int, str, float, float, str | None]  # (minute, side, qty, price, origin)


def _r8_same(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return bool(left == pytest.approx(right))


def _r8_live_manifest(
    root: Path, fills: Sequence[_R8Fill], seqs: Sequence[int | None]
) -> dict[str, Any]:
    """Synthetic LIVE1 ledger under ``root`` (a tmp_path child) -> public performance manifest."""
    m_dir = root / "manifests"
    l_dir = root / "live" / "manifests"
    m_dir.mkdir(parents=True)
    l_dir.mkdir(parents=True)
    with duckdb.connect(str(l_dir / "paper_lane_live1.duckdb"), config={"threads": "1"}) as conn:
        _create_tca_table(conn)
        conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN origin VARCHAR")
        conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN event_seq BIGINT")
        conn.executemany(
            _R8_TCA_SQL,
            [
                (
                    f"2026-10-15T14:{minute:02d}:00Z",
                    "ALPACA_LIVE1",
                    "LV1",
                    f"ord-{idx}",
                    "AMD",
                    side,
                    qty,
                    price,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    f"ex-{idx}",
                    origin,
                    seqs[idx],
                )
                for idx, (minute, side, qty, price, origin) in enumerate(fills)
            ],
        )
    return build_live_lane_performance_manifest(m_dir, live_manifest_dir=l_dir)


def _r8_explicit_orderings(fills: Sequence[_R8Fill]) -> list[list[int]]:
    """One unique ``event_seq`` assignment per causal ordering of every tied timestamp group."""
    import itertools

    groups: dict[int, list[int]] = {}
    for idx, fill in enumerate(fills):
        groups.setdefault(fill[0], []).append(idx)
    per_group = [list(itertools.permutations(idxs)) for idxs in groups.values()]
    orderings: list[list[int]] = []
    for combo in itertools.product(*per_group):
        seqs = [0] * len(fills)
        nxt = 1
        for perm in combo:
            for idx in perm:
                seqs[idx] = nxt
                nxt += 1
        orderings.append(seqs)
    return orderings


def _r8_assert_tie_oracle(
    tmp_path: Path, label: str, fills: Sequence[_R8Fill]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Shared Unit C oracle; returns ``(no_sequence_manifest, explicit_ordering_manifests)``."""
    orderings = _r8_explicit_orderings(fills)
    assert 1 <= len(orderings) <= 48
    noseq = _r8_live_manifest(tmp_path / label / "noseq", fills, [None] * len(fills))
    explicit = [
        _r8_live_manifest(tmp_path / label / f"seq{n}", fills, seqs)
        for n, seqs in enumerate(orderings)
    ]
    # A unique explicit event_seq is a proven causal order: always definite and complete.
    for man in explicit:
        e_ls = man["live_summary"]
        assert e_ls["economics_complete"] is True
        assert e_ls["unresolved_ambiguous_ties_count"] == 0
        assert e_ls["indeterminate_trade_metrics"] == []
        for e_rec in e_ls["results_by_origin"].values():
            assert e_rec["economics_complete"] is True
            assert e_rec.get("indeterminate_metrics", []) == []

    n_ls = noseq["live_summary"]
    n_fifo = noseq["fifo_attribution"]
    n_rbo: dict[str, dict[str, Any]] = n_ls["results_by_origin"]
    indet = set(n_fifo["indeterminate_trade_metrics"])
    assert set(n_ls["indeterminate_trade_metrics"]) == indet
    everything_agreed = True
    realized_disagreed = False

    # Total realized PnL.
    totals = {m["fifo_attribution"]["realized_pnl_usd"] for m in explicit}
    if len(totals) == 1:
        want_total = next(iter(totals))
        assert n_fifo["realized_pnl_usd"] == pytest.approx(want_total), label
        assert n_ls["realized_pnl_usd"] == pytest.approx(want_total), label
        assert n_fifo["economics_complete"] is True, label
        assert n_fifo["unresolved_ambiguous_ties_count"] == 0, label
    else:
        everything_agreed = False
        realized_disagreed = True
        assert n_fifo["economics_complete"] is False, label

    # Overall trade metrics.
    for fig in _R8_TRADE_FIGS:
        vals = {m["fifo_attribution"][fig] for m in explicit}
        if len(vals) == 1:
            want = next(iter(vals))
            assert fig not in indet, (label, fig, "withheld although every ordering agrees")
            assert _r8_same(n_fifo[fig], want), (label, fig, n_fifo[fig], want)
            assert _r8_same(n_ls[fig], want), (label, fig, n_ls[fig], want)
        else:
            everything_agreed = False
            assert fig in indet, (label, fig, sorted(map(str, vals)), "published as complete")

    # Per-origin figures.
    origins = set(n_rbo)
    for man in explicit:
        origins |= set(man["live_summary"]["results_by_origin"])

    def _val(man: dict[str, Any], origin: str, fig: str) -> Any:
        rec = man["live_summary"]["results_by_origin"].get(origin)
        if rec is None:
            return None if fig in _R8_ORIGIN_RATIO_FIGS else 0
        return rec[fig]

    def _flags(origin: str) -> set[str]:
        return set((n_rbo.get(origin) or {}).get("indeterminate_metrics", []))

    named_flagged: set[str] = set()
    for origin in sorted(origins - {"UNKNOWN"}):
        for fig in _R8_ORIGIN_SUM_FIGS + _R8_ORIGIN_RATIO_FIGS:
            vals = {_val(m, origin, fig) for m in explicit}
            if len(vals) == 1:
                want = next(iter(vals))
                assert fig not in _flags(origin), (label, origin, fig, "withheld although agreed")
                assert _r8_same(_val(noseq, origin, fig), want), (
                    label,
                    origin,
                    fig,
                    _val(noseq, origin, fig),
                    want,
                )
            else:
                everything_agreed = False
                named_flagged.add(fig)
                assert fig in _flags(origin), (label, origin, fig, "published as complete")
                if fig == "realized_pnl_usd":
                    realized_disagreed = True
                    assert n_rbo[origin]["economics_complete"] is False, (label, origin)

    # UNKNOWN carries its own agreed figures plus the flagged residual of withheld named amounts.
    for fig in _R8_ORIGIN_SUM_FIGS:
        sums = {round(sum(_val(m, o, fig) for o in origins), 6) for m in explicit}
        if len(sums) == 1:
            got_sum = sum(_val(noseq, o, fig) for o in origins)
            assert got_sum == pytest.approx(next(iter(sums))), (label, fig, "total not preserved")
        unk_vals = {_val(m, "UNKNOWN", fig) for m in explicit}
        n_unk = _val(noseq, "UNKNOWN", fig)
        if len(unk_vals) == 1 and fig not in named_flagged:
            assert fig not in _flags("UNKNOWN"), (label, "UNKNOWN", fig)
            assert _r8_same(n_unk, next(iter(unk_vals))), (label, "UNKNOWN", fig, n_unk)
        elif len(unk_vals) != 1 or not _r8_same(n_unk, next(iter(unk_vals))):
            if len(unk_vals) != 1:
                everything_agreed = False
            assert fig in _flags("UNKNOWN"), (label, "UNKNOWN", fig, "residual not flagged")

    if everything_agreed:
        assert n_ls["economics_complete"] is True, (label, "complete under every ordering")
        assert n_ls["unresolved_ambiguous_ties_count"] == 0, label
        assert indet == set(), label
        for origin, rec in n_rbo.items():
            assert rec["economics_complete"] is True, (label, origin)
            assert rec.get("indeterminate_metrics", []) == [], (label, origin)
    if realized_disagreed:
        assert n_ls["economics_complete"] is False, (label, "order-sensitive PnL flagged complete")
    return noseq, explicit


_R8_F3: tuple[_R8Fill, ...] = (
    (0, "BUY", 1.0, 80.0, _R8_SCN),
    (0, "BUY", 1.0, 90.0, _R8_SCN),
    (1, "BUY", 1.0, 100.0, _R8_SCN),
    (1, "BUY", 1.0, 110.0, _R8_SCN),
    (2, "SELL", 4.0, 150.0, None),
)
_R8_F4_STEP1: tuple[_R8Fill, ...] = (
    (0, "BUY", 10.0, 100.0, _R8_SCN),
    (1, "BUY", 1.0, 200.0, _R8_MAN),
    (1, "SELL", 1.0, 150.0, None),
)
_R8_F4_STEP2: tuple[_R8Fill, ...] = (*_R8_F4_STEP1, (2, "SELL", 10.0, 150.0, None))
_R8_F5: tuple[_R8Fill, ...] = (
    (0, "BUY", 1.0, 100.0, _R8_SCN),
    (1, "BUY", 1.0, 120.0, _R8_MAN),
    (2, "SELL", 1.0, 110.0, None),
    (2, "SELL", 1.0, 115.0, None),
)


def test_r8_codex_r5_f3_one_sale_spanning_two_tied_groups_is_one_winning_trade(
    tmp_path: Path,
) -> None:
    """R8 (Codex R5 F3): tied buys 80/90 then 100/110, one sale of 4 @150 = ONE win of +$220."""
    noseq, explicit = _r8_assert_tie_oracle(tmp_path, "f3", _R8_F3)
    for man in (noseq, *explicit):
        for scope in (man["live_summary"], man["fifo_attribution"]):
            assert scope["roundtrips"] == 1
            assert scope["win_count"] == 1
            assert scope["loss_count"] == 0
            assert scope["realized_pnl_usd"] == pytest.approx(220.0)
            assert scope["avg_win_usd"] == pytest.approx(220.0)
            assert scope["expectancy_usd"] == pytest.approx(220.0)
            assert scope["indeterminate_trade_metrics"] == []
            assert scope["economics_complete"] is True
        scn = man["live_summary"]["results_by_origin"][_R8_SCN]
        assert scn["realized_pnl_usd"] == pytest.approx(220.0)
        assert scn["lifecycle_count"] == 1
        assert scn["win_count"] == 1
        assert scn["matched_slice_count"] == 4


def test_r8_codex_r5_f4_mixed_timestamp_keeps_the_already_known_fifo_owner(
    tmp_path: Path,
) -> None:
    """R8 (Codex R5 F4): long 10 scanner@100, tied manual BUY 1@200 + SELL 1@150, then SELL 10."""
    step1, explicit1 = _r8_assert_tie_oracle(tmp_path, "f4_step1", _R8_F4_STEP1)
    for man in (step1, *explicit1):
        ls = man["live_summary"]
        assert ls["realized_pnl_usd"] == pytest.approx(50.0)
        assert ls["unresolved_ambiguous_ties_count"] == 0
        assert ls["economics_complete"] is True
        rbo = ls["results_by_origin"]
        assert rbo[_R8_SCN]["realized_pnl_usd"] == pytest.approx(50.0)
        assert rbo[_R8_MAN]["realized_pnl_usd"] == pytest.approx(0.0)
        assert rbo.get("UNKNOWN", {}).get("realized_pnl_usd", 0.0) == pytest.approx(0.0)

    step2, explicit2 = _r8_assert_tie_oracle(tmp_path, "f4_step2", _R8_F4_STEP2)
    for man in (step2, *explicit2):
        ls = man["live_summary"]
        assert ls["realized_pnl_usd"] == pytest.approx(450.0)
        assert ls["roundtrips"] == 2
        assert ls["win_count"] == 2
        assert ls["unresolved_ambiguous_ties_count"] == 0
        assert ls["economics_complete"] is True
        rbo = ls["results_by_origin"]
        assert rbo[_R8_SCN]["realized_pnl_usd"] == pytest.approx(500.0)
        assert rbo[_R8_MAN]["realized_pnl_usd"] == pytest.approx(-50.0)
        assert rbo.get("UNKNOWN", {}).get("realized_pnl_usd", 0.0) == pytest.approx(0.0)
        assert rbo.get("UNKNOWN", {}).get("matched_slice_count", 0) == 0


def test_r8_codex_r5_f5_tied_sales_ending_flat_withhold_owner_split_and_profit_factor(
    tmp_path: Path,
) -> None:
    """R8 (Codex R5 F5): scanner@100 + manual@120, tied SELL 110 & SELL 115 -> only +$5 is sure."""
    noseq, explicit = _r8_assert_tie_oracle(tmp_path, "f5", _R8_F5)
    fwd, rev = explicit[0], explicit[-1]
    # Each explicit ordering publishes its own definite split as complete economics.
    for man, scn_pnl, man_pnl, pf in ((fwd, 10.0, -5.0, 2.0), (rev, 15.0, -10.0, 1.5)):
        ls = man["live_summary"]
        assert ls["economics_complete"] is True
        assert ls["realized_pnl_usd"] == pytest.approx(5.0)
        assert ls["profit_factor"] == pytest.approx(pf)
        assert ls["results_by_origin"][_R8_SCN]["realized_pnl_usd"] == pytest.approx(scn_pnl)
        assert ls["results_by_origin"][_R8_MAN]["realized_pnl_usd"] == pytest.approx(man_pnl)

    ls = noseq["live_summary"]
    fifo = noseq["fifo_attribution"]
    # The certain total is preserved ...
    assert ls["realized_pnl_usd"] == pytest.approx(5.0)
    assert fifo["realized_pnl_usd"] == pytest.approx(5.0)
    assert ls["roundtrips"] == 2
    assert ls["win_count"] == 1
    assert ls["loss_count"] == 1
    assert ls["win_rate"] == pytest.approx(0.5)
    # ... while the order-sensitive trade metrics are withheld and named.
    assert ls["profit_factor"] is None
    assert ls["avg_win_usd"] is None
    assert ls["avg_loss_usd"] is None
    assert {"profit_factor", "avg_win_usd", "avg_loss_usd"} <= set(
        ls["indeterminate_trade_metrics"]
    )
    # Owner amounts are withheld, flagged incomplete, and the unattributed total is preserved.
    rbo = ls["results_by_origin"]
    for owner in (_R8_SCN, _R8_MAN):
        assert rbo[owner]["realized_pnl_usd"] == pytest.approx(0.0)
        assert "realized_pnl_usd" in rbo[owner]["indeterminate_metrics"]
        assert rbo[owner]["economics_complete"] is False
    assert rbo["UNKNOWN"]["realized_pnl_usd"] == pytest.approx(5.0)
    assert sum(rec["realized_pnl_usd"] for rec in rbo.values()) == pytest.approx(5.0)
    assert ls["economics_complete"] is False
    assert noseq["entry_decision_lifecycle"]["economics_complete"] is False


_R8_NEIGHBOURS: dict[str, tuple[_R8Fill, ...]] = {
    # Tied sales at the SAME price ending flat: order cannot matter, so everything is complete.
    "tied_same_price_sales_flat": (
        (0, "BUY", 1.0, 100.0, _R8_SCN),
        (1, "BUY", 1.0, 120.0, _R8_MAN),
        (2, "SELL", 1.0, 110.0, None),
        (2, "SELL", 1.0, 110.0, None),
    ),
    # A single closing sale spanning THREE tied opening groups is one trade.
    "one_sale_spanning_three_tied_groups": (
        (0, "BUY", 1.0, 80.0, _R8_SCN),
        (0, "BUY", 1.0, 90.0, _R8_SCN),
        (1, "BUY", 1.0, 100.0, _R8_SCN),
        (1, "BUY", 1.0, 110.0, _R8_SCN),
        (2, "BUY", 1.0, 120.0, _R8_SCN),
        (2, "BUY", 1.0, 130.0, _R8_SCN),
        (3, "SELL", 6.0, 150.0, None),
    ),
    # Short-side mirror of finding 4 (both steps).
    "short_mirror_f4_step1": (
        (0, "SELL", 10.0, 100.0, _R8_SCN),
        (1, "SELL", 1.0, 50.0, _R8_MAN),
        (1, "BUY", 1.0, 80.0, None),
    ),
    "short_mirror_f4_step2": (
        (0, "SELL", 10.0, 100.0, _R8_SCN),
        (1, "SELL", 1.0, 50.0, _R8_MAN),
        (1, "BUY", 1.0, 80.0, None),
        (2, "BUY", 10.0, 80.0, None),
    ),
    # Short-side mirror of finding 5.
    "short_mirror_f5": (
        (0, "SELL", 1.0, 120.0, _R8_SCN),
        (1, "SELL", 1.0, 100.0, _R8_MAN),
        (2, "BUY", 1.0, 110.0, None),
        (2, "BUY", 1.0, 105.0, None),
    ),
    # One sale spanning an ordered lot, a whole two-owner tied group and a later lot.
    "one_sale_spanning_lot_tied_group_lot": (
        (0, "BUY", 1.0, 90.0, _R8_SCN),
        (1, "BUY", 1.0, 100.0, _R8_SCN),
        (1, "BUY", 1.0, 110.0, _R8_MAN),
        (2, "BUY", 1.0, 120.0, _R8_MAN),
        (3, "SELL", 4.0, 150.0, None),
    ),
    # Tied sales inside ONE opening lot: nothing can depend on their order.
    "tied_sales_inside_single_lot": (
        (0, "BUY", 3.0, 100.0, _R8_SCN),
        (1, "SELL", 1.0, 110.0, None),
        (1, "SELL", 1.0, 120.0, None),
    ),
    # Tied different-price sales over two lots of ONE owner: owner total is certain, the
    # per-trade split (profit factor) is not.
    "tied_sales_two_lots_one_owner_win_loss": (
        (0, "BUY", 1.0, 100.0, _R8_SCN),
        (1, "BUY", 1.0, 120.0, _R8_SCN),
        (2, "SELL", 1.0, 110.0, None),
        (2, "SELL", 1.0, 115.0, None),
    ),
    "tied_sales_two_lots_one_owner_both_win": (
        (0, "BUY", 1.0, 100.0, _R8_SCN),
        (1, "BUY", 1.0, 105.0, _R8_SCN),
        (2, "SELL", 1.0, 110.0, None),
        (2, "SELL", 1.0, 115.0, None),
    ),
    "r4_f7_tied_buys_two_uniform_closes": (
        (0, "BUY", 1.0, 100.0, None),
        (0, "BUY", 1.0, 120.0, None),
        (1, "SELL", 1.0, 150.0, None),
        (2, "SELL", 1.0, 150.0, None),
    ),
    "r4_f7_tied_buys_win_and_loss_closes": (
        (0, "BUY", 1.0, 98.0, None),
        (0, "BUY", 1.0, 102.0, None),
        (1, "SELL", 1.0, 150.0, None),
        (2, "SELL", 1.0, 50.0, None),
    ),
}


@pytest.mark.parametrize("label", sorted(_R8_NEIGHBOURS))
def test_r8_codex_r5_tied_fill_neighbours_obey_every_ordering_oracle(
    tmp_path: Path, label: str
) -> None:
    """R8 (Codex R5 F3-F5 class): each neighbour publishes exactly what every ordering agrees on."""
    _r8_assert_tie_oracle(tmp_path, label, _R8_NEIGHBOURS[label])


def test_r8_codex_r5_tied_fill_neighbours_pin_definite_public_figures(tmp_path: Path) -> None:
    """R8 (Codex R5 F3-F5 class): explicit public numbers for the named neighbour cases."""
    # Tied same-price sales ending flat are complete: scanner +$10, manual -$10, PF 1.0.
    same, _ = _r8_assert_tie_oracle(
        tmp_path, "pin_same", _R8_NEIGHBOURS["tied_same_price_sales_flat"]
    )
    s_ls = same["live_summary"]
    assert s_ls["economics_complete"] is True
    assert s_ls["realized_pnl_usd"] == pytest.approx(0.0)
    assert s_ls["profit_factor"] == pytest.approx(1.0)
    assert s_ls["results_by_origin"][_R8_SCN]["realized_pnl_usd"] == pytest.approx(10.0)
    assert s_ls["results_by_origin"][_R8_MAN]["realized_pnl_usd"] == pytest.approx(-10.0)

    # One sale spanning three tied opening groups: one win of +$270.
    three, _ = _r8_assert_tie_oracle(
        tmp_path, "pin_three", _R8_NEIGHBOURS["one_sale_spanning_three_tied_groups"]
    )
    t_ls = three["live_summary"]
    assert (t_ls["roundtrips"], t_ls["win_count"], t_ls["loss_count"]) == (1, 1, 0)
    assert t_ls["realized_pnl_usd"] == pytest.approx(270.0)
    assert t_ls["avg_win_usd"] == pytest.approx(270.0)
    assert t_ls["economics_complete"] is True

    # Short mirror of finding 4: scanner +$200, manual -$30, nothing in UNKNOWN.
    short2, _ = _r8_assert_tie_oracle(
        tmp_path, "pin_short", _R8_NEIGHBOURS["short_mirror_f4_step2"]
    )
    sh_rbo = short2["live_summary"]["results_by_origin"]
    assert short2["live_summary"]["economics_complete"] is True
    assert sh_rbo[_R8_SCN]["realized_pnl_usd"] == pytest.approx(200.0)
    assert sh_rbo[_R8_MAN]["realized_pnl_usd"] == pytest.approx(-30.0)
    assert sh_rbo.get("UNKNOWN", {}).get("realized_pnl_usd", 0.0) == pytest.approx(0.0)


def test_r8_codex_r5_tied_fill_private_engines_agree_with_public_surface() -> None:
    """R8 (Codex R5 F3-F5): the private FIFO + origin engines give the same answers directly."""
    from tier0_sota.live.performance import _compute_origin_attributed_results

    def _rows(fills: Sequence[_R8Fill], seq: bool) -> list[dict[str, Any]]:
        return [
            {
                "account": "A",
                "symbol": "AMD",
                "side": side,
                "filled_qty": Decimal(str(qty)),
                "fill_price": Decimal(str(price)),
                "ts_utc": f"2026-10-15T14:{minute:02d}:00Z",
                "broker_order_id": f"o-{idx}",
                "origin": origin,
                **({"event_seq": idx} if seq else {}),
            }
            for idx, (minute, side, qty, price, origin) in enumerate(fills)
        ]

    f3 = compute_fifo_roundtrip_attribution(_rows(_R8_F3, seq=False))
    assert (f3["roundtrips"], f3["win_count"], f3["loss_count"]) == (1, 1, 0)
    assert f3["avg_win_usd"] == pytest.approx(220.0)
    assert f3["economics_complete"] is True

    f4 = _compute_origin_attributed_results((), _rows(_R8_F4_STEP2, seq=False))
    assert f4[_R8_SCN]["realized_pnl_usd"] == pytest.approx(500.0)
    assert f4[_R8_MAN]["realized_pnl_usd"] == pytest.approx(-50.0)
    assert f4.get("UNKNOWN", {}).get("realized_pnl_usd", 0.0) == pytest.approx(0.0)

    f5 = compute_fifo_roundtrip_attribution(_rows(_R8_F5, seq=False))
    assert f5["realized_pnl_usd"] == pytest.approx(5.0)
    assert f5["profit_factor"] is None
    assert "profit_factor" in f5["indeterminate_trade_metrics"]
    f5_seq = compute_fifo_roundtrip_attribution(_rows(_R8_F5, seq=True))
    assert f5_seq["profit_factor"] == pytest.approx(2.0)
    assert f5_seq["indeterminate_trade_metrics"] == []
    f5_orig = _compute_origin_attributed_results((), _rows(_R8_F5, seq=False))
    assert f5_orig[_R8_SCN]["economics_complete"] is False
    assert f5_orig[_R8_MAN]["economics_complete"] is False
    assert sum(rec["realized_pnl_usd"] for rec in f5_orig.values()) == pytest.approx(5.0)


# --------------------------------------------------------------------------------------------
# R8 (Codex R5 finding 6): a lane may only report complete economics after a successful ledger
# snapshot read. Every ledger below is synthetic and lives under tmp_path.
# --------------------------------------------------------------------------------------------
_R8_FARM_ACCOUNTS: tuple[str, ...] = ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3", "IBKR_DU_4002")


def _r8_synthetic_lane_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, account: str
) -> tuple[Callable[[str], tuple[PaperPerformanceAggregator, Path]], list[Path]]:
    """Lane factory whose ledger lookup provably cannot leave the synthetic ``tmp_path`` root."""
    from tier0_sota.live import performance as perf_mod

    root = tmp_path.resolve()
    read_paths: list[Path] = []
    real_reader = perf_mod._read_duckdb_counts

    def _spy_reader(duck_path: Path, *args: Any, **kwargs: Any) -> dict[str, Any]:
        read_paths.append(Path(duck_path))
        return real_reader(duck_path, *args, **kwargs)

    def _refuse_default_dir() -> Path:
        raise AssertionError("lane lookup escaped the synthetic tmp_path ledger root")

    monkeypatch.setattr(perf_mod, "_read_duckdb_counts", _spy_reader)
    monkeypatch.setattr(perf_mod, "default_manifest_dir", _refuse_default_dir)

    def _lane(label: str) -> tuple[PaperPerformanceAggregator, Path]:
        m_dir = tmp_path / label / "manifests"
        m_dir.mkdir(parents=True)
        agg = PaperPerformanceAggregator(manifest_dir=m_dir)
        ledger = agg._resolve_duckdb_path(account)
        assert ledger.resolve().is_relative_to(root)
        assert ledger.parent == m_dir
        assert ledger.name.startswith("paper_lane_") and ledger.suffix == ".duckdb"
        return agg, ledger

    return _lane, read_paths


@pytest.mark.parametrize("account", _R8_FARM_ACCOUNTS)
def test_r8_codex_r5_f6_lane_without_readable_ledger_never_reports_complete_economics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    account: str,
) -> None:
    """R8 (Codex R5 F6): missing or unreadable lane ledger -> economics_complete=False."""
    _lane, read_paths = _r8_synthetic_lane_factory(tmp_path, monkeypatch, account)

    # (a) No ledger file at all.
    agg_a, ledger_a = _lane("missing")
    assert not ledger_a.exists()
    got_a = agg_a.collect_lane_metrics(account)
    assert got_a["economics_complete"] is False
    assert got_a["snapshot_available"] is False
    assert isinstance(got_a["unavailable_reason"], str)
    assert "LEDGER_MISSING" in got_a["unavailable_reason"]
    assert ledger_a.name in got_a["unavailable_reason"]
    assert got_a["realized_pnl_usd"] == pytest.approx(0.0)

    # (b) A synthetic unreadable ledger (not a DuckDB database).
    agg_b, ledger_b = _lane("unreadable")
    ledger_b.write_bytes(b"synthetic-not-a-duckdb-database\x00" * 64)
    got_b = agg_b.collect_lane_metrics(account)
    assert got_b["economics_complete"] is False
    assert got_b["snapshot_available"] is False
    assert isinstance(got_b["unavailable_reason"], str)
    assert "DUCKDB_SNAPSHOT_UNAVAILABLE" in got_b["unavailable_reason"]
    assert got_b["realized_pnl_usd"] == pytest.approx(0.0)

    # Every ledger the reader was handed is a synthetic path under tmp_path.
    assert len(read_paths) == 2
    assert all(p.resolve().is_relative_to(tmp_path.resolve()) for p in read_paths)


@pytest.mark.parametrize("account", _R8_FARM_ACCOUNTS)
def test_r8_codex_r5_f6_control_readable_ledgers_keep_their_meaning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    account: str,
) -> None:
    """R8 (Codex R5 F6) CONTROLS, green at 76df4e0d: zero-row ledger and R4 F9 null price."""
    _lane, read_paths = _r8_synthetic_lane_factory(tmp_path, monkeypatch, account)

    # A readable ledger with a valid schema and zero rows keeps its current meaning: a
    # successful snapshot with nothing excluded is complete.
    agg_c, ledger_c = _lane("empty")
    with duckdb.connect(str(ledger_c), config={"threads": "1"}) as conn:
        _create_tca_table(conn)
    got_c = agg_c.collect_lane_metrics(account)
    assert got_c["economics_complete"] is True
    assert got_c["tca_fills_count"] == 0
    assert got_c["excluded_fills_count"] == 0
    assert got_c.get("snapshot_available", True) is True
    assert got_c.get("unavailable_reason") is None

    # The R4 F9 null-price ledger is still INVALID_PRICE and incomplete.
    agg_d, ledger_d = _lane("nullpx")
    with duckdb.connect(str(ledger_d), config={"threads": "1"}) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, ts_utc VARCHAR, broker_order_id VARCHAR, "
            "implementation_shortfall_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO paper_tca_fills VALUES (?, 'NVDA', 'BUY', 1.0, NULL, "
            "'2026-10-15T14:00:00Z', 'ord-null-px', 2.0)",
            [account],
        )
    got_d = agg_d.collect_lane_metrics(account)
    assert got_d["excluded_fill_reasons"] == {"INVALID_PRICE": 1}
    assert got_d["economics_complete"] is False
    assert got_d.get("snapshot_available", True) is True

    assert len(read_paths) == 2
    assert all(p.resolve().is_relative_to(tmp_path.resolve()) for p in read_paths)


def test_r8_codex_r5_f6_aggregate_marks_each_unread_lane_incomplete(tmp_path: Path) -> None:
    """R8 (Codex R5 F6 class): aggregate() never upgrades an unread lane to complete."""
    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True)
    agg = PaperPerformanceAggregator(manifest_dir=m_dir)
    with duckdb.connect(
        str(agg._resolve_duckdb_path("ALPACA_PA1")), config={"threads": "1"}
    ) as conn:
        _create_tca_table(conn)
    agg._resolve_duckdb_path("ALPACA_PA3").write_bytes(b"synthetic-not-a-duckdb-database" * 8)
    for acct in _R8_FARM_ACCOUNTS:
        assert agg._resolve_duckdb_path(acct).resolve().is_relative_to(tmp_path.resolve())
    doc = agg.aggregate(accounts=_R8_FARM_ACCOUNTS)
    lanes = doc["per_lane"]
    assert lanes["ALPACA_PA1"]["economics_complete"] is True
    for unread in ("ALPACA_PA2", "ALPACA_PA3", "IBKR_DU_4002"):
        assert lanes[unread]["economics_complete"] is False, unread
        assert lanes[unread]["snapshot_available"] is False, unread
        assert lanes[unread]["unavailable_reason"], unread
