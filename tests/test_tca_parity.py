"""Tests for Shadow-Replay Live/Paper-vs-Backtest TCA Parity reconciliation & Dagster asset."""

from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from tier0_sota.definitions import shadow_replay_tca_parity_reconciliation
from tier0_sota.live.tca_parity import (
    TCA_PARITY_MANIFEST_FILENAME,
    TCA_PARITY_MANIFEST_SCHEMA,
    TcaParityReconciliationManifestV1,
    normalize_leg_side,
    normalize_order_type,
    normalize_session_bucket,
    run_tca_parity_reconciliation,
)


def _seed_lane_duckdb(db_path: Path, rows: Sequence[tuple[object, ...]]) -> None:
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, "
            "side VARCHAR, session VARCHAR, route VARCHAR, protective_stop_mode VARCHAR, "
            "order_qty DOUBLE, filled_qty DOUBLE, arrival_price DOUBLE, fill_price DOUBLE, "
            "horizon_price DOUBLE, implementation_shortfall_bps DOUBLE, markout_60s_bps DOUBLE)"
        )
        con.executemany(
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    finally:
        con.close()


def test_tca_parity_normalizers() -> None:
    assert normalize_session_bucket("PRE_MARKET") == "PRE"
    assert normalize_session_bucket("RTH") == "RTH"
    assert normalize_session_bucket("AFTER_HOURS") == "AFTER"
    assert normalize_session_bucket("OVERNIGHT") == "OVN"
    assert normalize_session_bucket("BOATS") == "OVN"

    assert normalize_order_type("TRAILING_STOP") == "TRAILING_STOP"
    assert normalize_order_type("COLLARED_LIMIT_OTO") == "COLLARED_LIMIT"
    assert normalize_order_type("STOP_LIMIT") == "STOP_LIMIT"
    assert normalize_order_type("NATIVE_STOP_MARKET") == "STOP_MARKET"
    assert normalize_order_type("MARKET") == "MARKET"

    assert normalize_leg_side("BUY") == "LONG"
    assert normalize_leg_side("SELL_SHORT") == "SHORT"


def test_tca_parity_stratified_reconciliation_and_nautilus_replay(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)

    pa1_rows = [
        (
            "2026-10-14T12:30:00+00:00",
            "ALPACA_PA1",
            "ord-pre-1",
            "NVDA",
            "BUY",
            "PRE_MARKET",
            "ALPACA_SIP",
            "COLLARED_LIMIT_OTO",
            10.0,
            10.0,
            120.00,
            120.07,
            120.40,
            5.8,
            27.5,
        ),
        (
            "2026-10-14T14:05:00+00:00",
            "ALPACA_PA1",
            "ord-rth-1",
            "NVDA",
            "BUY",
            "RTH",
            "ALPACA_SIP",
            "TRAILING_STOP",
            10.0,
            10.0,
            120.50,
            120.55,
            121.00,
            4.1,
            37.3,
        ),
        (
            "2026-10-14T20:15:00+00:00",
            "ALPACA_PA1",
            "ord-aft-1",
            "NVDA",
            "SELL",
            "AFTER_HOURS",
            "ALPACA_SIP",
            "STOP_LIMIT",
            10.0,
            9.0,
            121.00,
            120.92,
            120.60,
            6.6,
            26.4,
        ),
    ]
    pa2_rows = [
        (
            "2026-10-14T02:10:00+00:00",
            "ALPACA_PA2",
            "ord-ovn-1",
            "SMCI",
            "SELL_SHORT",
            "OVERNIGHT",
            "BOATS",
            "COLLARED_STOP_LIMIT",
            15.0,
            15.0,
            45.00,
            44.96,
            44.60,
            8.9,
            80.0,
        ),
        (
            "2026-10-14T15:00:00+00:00",
            "ALPACA_PA2",
            "ord-rth-2",
            "SMCI",
            "BUY",
            "RTH",
            "ALPACA_SIP",
            "MARKET",
            15.0,
            15.0,
            44.80,
            44.83,
            45.10,
            6.7,
            60.2,
        ),
    ]
    _seed_lane_duckdb(manifests_dir / "paper_lane_pa1.duckdb", pa1_rows)
    _seed_lane_duckdb(manifests_dir / "paper_lane_pa2.duckdb", pa2_rows)

    payload = run_tca_parity_reconciliation(
        manifests_dir=manifests_dir,
        sim_cost_bps_1x=Decimal("6.87"),
        sim_cost_bps_2x=Decimal("13.74"),
        write_manifest=True,
    )
    out_file = manifests_dir / TCA_PARITY_MANIFEST_FILENAME
    assert out_file.is_file()

    # Validate strict Pydantic v2 contract on persisted JSON.
    disk_doc = json.loads(out_file.read_text(encoding="utf-8"))
    validated = TcaParityReconciliationManifestV1.model_validate(disk_doc)
    assert validated.schema_version == TCA_PARITY_MANIFEST_SCHEMA
    assert validated.paper_only is True and validated.live_execution_enabled is False
    assert validated.replay_engine in {"nautilus_backtest_engine", "nautilus_backtest_node"}
    assert validated.lanes_queried == ["paper_lane_pa1", "paper_lane_pa2"]
    assert validated.total_paper_fills == 5
    assert validated.symbols_replayed == ["NVDA", "SMCI"]
    assert validated.parity_within_2x_envelope is True

    # Stratified across all 4 session buckets and both legs.
    assert set(validated.by_session_bucket.keys()) == {"PRE", "RTH", "AFTER", "OVN"}
    assert set(validated.by_leg.keys()) == {"LONG", "SHORT"}
    assert len(validated.strata) == 5
    for s in validated.strata:
        assert s.session_bucket in {"PRE", "RTH", "AFTER", "OVN"}
        assert s.leg in {"LONG", "SHORT"}
        assert abs(s.fill_rate_drift - (s.paper_fill_rate - s.sim_fill_rate)) < 1e-5
        assert (
            abs(s.slippage_bps_drift - (s.paper_mean_slippage_bps - s.sim_mean_slippage_bps)) < 1e-3
        )

    rec = validated.recommendations
    assert rec.recommended_cost_bps_1x >= 6.87
    assert rec.recommended_cost_bps_2x == pytest.approx(2.0 * rec.recommended_cost_bps_1x, abs=0.02)
    assert set(rec.recommended_be_plus_fee_bps_by_session.keys()) == {"PRE", "RTH", "AFTER", "OVN"}
    assert payload["compounding_run_id"] == validated.compounding_run_id


def test_tca_parity_envelope_breach_and_dagster_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)
    breach_rows = [
        (
            "2026-10-14T14:30:00+00:00",
            "ALPACA_PA1",
            "ord-bad-1",
            "NVDA",
            "BUY",
            "RTH",
            "ALPACA_SIP",
            "MARKET",
            100.0,
            100.0,
            120.0,
            120.30,
            120.10,
            25.0,
            -16.6,
        ),
        (
            "2026-10-14T14:40:00+00:00",
            "ALPACA_PA1",
            "ord-bad-2",
            "NVDA",
            "SELL",
            "RTH",
            "ALPACA_SIP",
            "STOP_MARKET",
            100.0,
            100.0,
            120.0,
            119.70,
            119.50,
            25.0,
            16.6,
        ),
    ]
    _seed_lane_duckdb(manifests_dir / "paper_lane_pa1.duckdb", breach_rows)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))

    rep = shadow_replay_tca_parity_reconciliation()
    assert isinstance(rep, dict)
    assert rep["schema_version"] == TCA_PARITY_MANIFEST_SCHEMA
    assert rep["parity_within_2x_envelope"] is False
    assert float(rep["realized_notional_weighted_is_bps"]) == pytest.approx(25.0, abs=0.01)
    assert rep["recommendations"]["recommended_cost_bps_1x"] >= 25.0
    assert (manifests_dir / TCA_PARITY_MANIFEST_FILENAME).is_file()


def test_tca_parity_empty_manifests_graceful(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)
    rep = run_tca_parity_reconciliation(manifests_dir=manifests_dir, write_manifest=True)
    assert rep["replay_engine"] == "no_fills_observed"
    assert rep["total_paper_fills"] == 0
    assert rep["parity_within_2x_envelope"] is True
    assert rep["strata"] == []
    assert (manifests_dir / TCA_PARITY_MANIFEST_FILENAME).is_file()
