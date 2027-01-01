"""Tests for the TCA parity report (measured paper cost vs assumed cost) & its Dagster asset."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import polars as pl
import pytest

from tier0_sota.definitions import shadow_replay_tca_parity_reconciliation
from tier0_sota.discovery import (
    BAR_DURATION_NS,
    DISCOVERY_WALL_UTC_NS,
    PreWallViolationError,
    df_to_equity_and_bars,
)
from tier0_sota.engine import run_nautilus_signal_backtest
from tier0_sota.live.tca_parity import (
    TCA_PARITY_MANIFEST_FILENAME,
    TCA_PARITY_MANIFEST_SCHEMA,
    TcaParityReconciliationManifestV2,
    normalize_leg_side,
    normalize_order_type,
    normalize_session_bucket,
    run_tca_parity_reconciliation,
)
from tier0_sota.openbb_backend import main as openbb_main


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


def test_tca_parity_holds_measured_cost_and_no_simulated_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten complete buys at 5 bps. A replay of them filled one and reported a drift of 0.9."""
    rows = [
        (
            f"2026-10-14T14:{i:02d}:00+00:00",
            "ALPACA_PA1",
            f"ord-{i}",
            "NVDA",
            "BUY",
            "RTH",
            "ALPACA_SIP",
            "NATIVE_OTO_STOP",
            10.0,
            10.0,
            120.00,
            120.06,
            120.18,
            5.0,
            10.0,
        )
        for i in range(10)
    ]
    _seed_lane_duckdb(tmp_path / "paper_lane_pa1.duckdb", rows)

    rep = run_tca_parity_reconciliation(manifests_dir=tmp_path)
    assert rep["schema_version"] == "tier0.tca-parity-reconciliation-manifest.v2"

    measured = {
        "paper_fills_count": 10,
        "paper_mean_slippage_bps": 5.0,
        "parity_within_2x_envelope": True,
    }
    assert rep["strata"] == [
        measured
        | {
            "symbol": "NVDA",
            "session_bucket": "RTH",
            "order_type": "COLLARED_LIMIT",
            "leg": "LONG",
            "paper_orders_count": 10,
            "paper_fill_rate": 1.0,
            "notional_usd": 12006.0,
        }
    ]
    assert rep["by_leg"] == {"LONG": measured | {"strata_count": 1}}
    assert not re.search(r"drift|replay|sim_fill|_prob_", json.dumps(rep | {"manifest_path": None}))
    assert rep["realized_notional_weighted_is_bps"] == 5.0
    assert rep["realized_mean_markout_60s_bps"] == 10.0

    # The widget shows the 60-second move of the ledger under its own name.
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", tmp_path)
    report, ledger = openbb_main.persymbol_tca_parity_strata("NVDA")
    assert report.keys() == ledger.keys()
    assert (report["source"], report["paper_markout_60s_bps"]) == ("TCA_PARITY", None)
    assert (ledger["source"], ledger["paper_markout_60s_bps"]) == ("DUCKDB_PA1", 10.0)


@pytest.mark.parametrize("bad", ["-1", "Infinity", "NaN"])
def test_tca_parity_refuses_an_impossible_assumed_cost(tmp_path: Path, bad: str) -> None:
    fill = {"symbol": "NVDA", "implementation_shortfall_bps": 5.0, "arrival_price": 120.0}
    good = Decimal("6.87")
    for one, two in ((Decimal(bad), good), (good, Decimal(bad))):
        with pytest.raises(ValueError, match="assumed costs must be finite and >= 0"):
            run_tca_parity_reconciliation(
                tmp_path, sim_cost_bps_1x=one, sim_cost_bps_2x=two, fills_override=[fill]
            )
    assert not list(tmp_path.iterdir())


def test_tca_parity_stratified_reconciliation(tmp_path: Path) -> None:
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
    validated = TcaParityReconciliationManifestV2.model_validate(disk_doc)
    assert validated.schema_version == TCA_PARITY_MANIFEST_SCHEMA
    assert validated.paper_only is True and validated.live_execution_enabled is False
    assert validated.observational_postwall_only is True
    assert validated.lanes_queried == ["paper_lane_pa1", "paper_lane_pa2"]
    assert validated.total_paper_fills == 5
    assert validated.parity_within_2x_envelope is True

    # Stratified across all 4 session buckets and both legs.
    assert set(validated.by_session_bucket.keys()) == {"PRE", "RTH", "AFTER", "OVN"}
    assert set(validated.by_leg.keys()) == {"LONG", "SHORT"}
    assert len(validated.strata) == 5
    for s in validated.strata:
        assert s.session_bucket in {"PRE", "RTH", "AFTER", "OVN"}
        assert s.leg in {"LONG", "SHORT"}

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
    assert rep["observational_postwall_only"] is True
    assert rep["total_paper_fills"] == 0
    assert rep["parity_within_2x_envelope"] is True
    assert rep["strata"] == []
    assert (manifests_dir / TCA_PARITY_MANIFEST_FILENAME).is_file()


def _make_1m_bars_df(symbol: str, start_ts_ns: int, n_bars: int = 24) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    px = 120.0
    for i in range(n_bars):
        t_ns = start_ts_ns + i * BAR_DURATION_NS
        o_px = px
        c_px = px + (0.20 if i % 2 == 0 else -0.05)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "o": o_px,
                "h": max(o_px, c_px) + 0.15,
                "l": min(o_px, c_px) - 0.15,
                "c": c_px,
                "v": 50_000.0,
            }
        )
        px = c_px
    return pl.DataFrame(rows)


def test_signal_backtest_refuses_postwall_by_default_and_allows_observational_opt_in() -> None:
    postwall_start = int(datetime(2026, 11, 27, 15, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    assert postwall_start > DISCOVERY_WALL_UTC_NS
    postwall_bars = _make_1m_bars_df("NVDA", postwall_start, n_bars=24)
    postwall_sigs = {postwall_start + 3 * BAR_DURATION_NS: 1}

    prewall_start = int(datetime(2026, 10, 14, 15, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    prewall_bars = _make_1m_bars_df("NVDA", prewall_start, n_bars=24)
    prewall_sigs = {prewall_start + 3 * BAR_DURATION_NS: 1}
    postwall_market = _make_1m_bars_df("SPY", postwall_start, n_bars=24)

    # Strict fail-closed pre-wall enforcement remains untouched by default.
    with pytest.raises(PreWallViolationError):
        df_to_equity_and_bars(postwall_bars, "NVDA")
    with pytest.raises(PreWallViolationError):
        run_nautilus_signal_backtest(postwall_bars, postwall_sigs)
    with pytest.raises(PreWallViolationError):
        run_nautilus_signal_backtest(
            postwall_bars,
            postwall_sigs,
            allow_observational_postwall_replay=False,
        )
    with pytest.raises(PreWallViolationError):
        run_nautilus_signal_backtest(
            prewall_bars,
            prewall_sigs,
            market_bars_df=postwall_market,
        )

    # Default pre-wall run is NOT marked observational_only.
    pre_res = run_nautilus_signal_backtest(
        prewall_bars,
        prewall_sigs,
        auto_reverse=False,
        auto_reentry=False,
    )
    assert pre_res.observational_only is False
    assert pre_res.bars_processed == 24

    # Explicit observational-only post-wall shadow-replay succeeds and stamps observational_only.
    obs_res = run_nautilus_signal_backtest(
        postwall_bars,
        postwall_sigs,
        auto_reverse=False,
        auto_reentry=False,
        allow_observational_postwall_replay=True,
    )
    assert obs_res.observational_only is True
    assert obs_res.bars_processed == 24
    assert obs_res.fills_total >= 1


def test_tca_parity_reconciliation_postwall_nov_2026_fills(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)

    pa1_rows = [
        (
            "2026-11-27T13:15:00+00:00",
            "ALPACA_PA1",
            "ord-postwall-pre-1",
            "NVDA",
            "BUY",
            "PRE_MARKET",
            "ALPACA_EXTENDED",
            "COLLARED_LIMIT_OTO",
            10.0,
            10.0,
            138.00,
            138.05,
            138.30,
            3.6,
            18.1,
        ),
        (
            "2026-11-27T15:10:00Z",
            "ALPACA_PA1",
            "ord-postwall-rth-1",
            "NVDA",
            "BUY",
            "RTH",
            "ALPACA_PAPER",
            "NATIVE_STOP_EXIT",
            10.0,
            10.0,
            138.50,
            138.54,
            138.90,
            2.9,
            26.0,
        ),
    ]
    pa2_rows = [
        (
            "2026-11-28T01:45:00+00:00",
            "ALPACA_PA2",
            "ord-postwall-ovn-1",
            "SMCI",
            "SELL_SHORT",
            "OVERNIGHT",
            "BOATS",
            "COLLARED_STOP_LIMIT_SUPERVISED",
            20.0,
            20.0,
            42.00,
            41.97,
            41.70,
            7.1,
            64.3,
        ),
        (
            "2026-11-28T21:20:00Z",
            "ALPACA_PA2",
            "ord-postwall-aft-1",
            "SMCI",
            "SELL",
            "AFTER_HOURS",
            "ALPACA_EXTENDED",
            "STOP_LIMIT",
            20.0,
            20.0,
            41.80,
            41.77,
            41.60,
            7.2,
            40.7,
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

    disk_doc = json.loads(out_file.read_text(encoding="utf-8"))
    validated = TcaParityReconciliationManifestV2.model_validate(disk_doc)
    assert disk_doc["observational_postwall_only"] is True
    assert payload["observational_postwall_only"] is True
    assert validated.observational_postwall_only is True
    assert validated.paper_only is True
    assert validated.live_execution_enabled is False
    assert validated.total_paper_fills == 4
    assert set(validated.by_session_bucket.keys()) == {"PRE", "RTH", "AFTER", "OVN"}
    assert set(validated.by_leg.keys()) == {"LONG", "SHORT"}
    assert validated.parity_within_2x_envelope is True
