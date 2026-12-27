"""Unit & integration tests for H120 owner-philosophy study."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from scripts import run_h120_prewall_study as h120
from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog


@pytest.mark.parametrize(("direction", "book"), [(1, "LONG"), (-1, "SHORT")])
def test_h120_below_entry_adverse_cut_and_protection(tmp_path, direction, book):
    # Enter around bar 8 (~100.0), then drift adversely ~1.15% (inside 2.00% hard stop).
    t = int(datetime(2024, 1, 2, 14, 30, tzinfo=UTC).timestamp()) * 10**9
    px = [100.0] * 10 + [100.0 - direction * 0.16 * i for i in range(1, 23)]
    bar = pl.DataFrame(
        {
            "symbol": ["PLTR"] * len(px),
            "t_ns": [t + i * h120.MINUTE for i in range(len(px))],
            "o": px,
            "h": [p + 0.04 for p in px],
            "l": [p - 0.04 for p in px],
            "c": px,
            "v": [25000.0] * len(px),
        }
    )
    populate_nautilus_parquet_catalog(bar, tmp_path / "cat")
    ts = t + 8 * h120.MINUTE
    cal = {"PLTR": {"min_trailing_pct": "0.002000", "ultra_liquid_tier": True}}

    pri = h120.replay(
        h120.opening.Panel(tmp_path / "cat", pl.DataFrame(), ["2024-01-02"], len(px)),
        {"PLTR": {ts: (direction, 0, direction, 0.012)}},
        book,
        1,
        primary_arm=True,
        per_symbol_min_trail=cal,
        sheet=tmp_path / f"native_{book}.html",
    )
    ctrl = h120.replay(
        h120.opening.Panel(tmp_path / "cat", pl.DataFrame(), ["2024-01-02"], len(px)),
        {"PLTR": {ts: (direction, 0, direction, 0.012)}},
        book,
        1,
        primary_arm=False,
        per_symbol_min_trail=None,
    )
    assert pri["entries"] == [("PLTR", ts, direction)]
    assert pri["adverse_cut_exits"] >= 1
    assert ctrl["adverse_cut_exits"] == 0
    assert pri["unprotected_shares_count"] == pri["eof_unprotected_shares"] == 0
    assert pri["open_positions_at_eof"] == pri["outside_window_exposures"] == 0
    assert (tmp_path / f"native_{book}.html").stat().st_size > 0


def test_h120_climax_flatten_exits_without_flipping_book(tmp_path):
    t = int(datetime(2024, 1, 2, 14, 30, tzinfo=UTC).timestamp()) * 10**9
    px = [100.0 + 0.03 * i for i in range(33)]
    bar = pl.DataFrame(
        {
            "symbol": ["PLTR"] * len(px),
            "t_ns": [t + i * h120.MINUTE for i in range(len(px))],
            "o": px,
            "h": [p + 0.05 for p in px],
            "l": [p - 0.05 for p in px],
            "c": px,
            "v": [25000.0] * len(px),
        }
    )
    populate_nautilus_parquet_catalog(bar, tmp_path / "cat")
    ts_entry = t + 8 * h120.MINUTE
    ts_climax = t + 11 * h120.MINUTE
    tape = {"PLTR": {ts_entry: (1, 0, 1, 0.005), ts_climax: (0, -1, 1, 0.005)}}
    res = h120.replay(
        h120.opening.Panel(tmp_path / "cat", pl.DataFrame(), ["2024-01-02"], len(px)),
        tape,
        "LONG",
        1,
        primary_arm=True,
        per_symbol_min_trail={"PLTR": {"min_trailing_pct": "0.002000"}},
    )
    assert res["climax_flatten_exits"] >= 1
    assert res["entries"] == [("PLTR", ts_entry, 1)]
    assert res["unprotected_shares_count"] == res["open_positions_at_eof"] == 0


def test_h120_decisions_early_ignition_and_climax_reversal():
    day = "2024-01-02"
    rows = []
    # Benchmarks strictly bullish (+1)
    for sym in h120.BMS:
        for i in range(12):
            px = 100.0 + 0.05 * i
            rows.append(
                (sym, (i + 1) * h120.MINUTE, 571 + i, day, px, px + 0.02, px - 0.02, px, 1000.0)
            )
    # PLTR: 6 warmup bars (0..5), early ignition at bar 6, oversold climax hammer at bar 9.
    for i in range(12):
        ts = (i + 1) * h120.MINUTE
        m = 571 + i
        if i < 6:
            op = cl = 100.0
            hi, lo, vol = 100.01, 99.99, 1000.0
        elif i == 6:
            op, hi, lo, cl, vol = 100.0, 100.65, 100.0, 100.60, 4000.0
        elif i == 9:
            # Oversold hammer below VWAP with strong lower wick reclaim -> climax_sign = +1
            op, hi, lo, cl, vol = 97.6, 98.1, 96.8, 97.9, 2500.0
        else:
            op, hi, lo, cl, vol = 100.2, 100.25, 100.15, 100.2, 1000.0
        rows.append(("PLTR", ts, m, day, op, hi, lo, cl, vol))

    df = pl.DataFrame(rows, schema=["symbol", "ts", "minute", "day", *"ohlcv"], orient="row")
    tapes, stats = h120.decisions(h120.features(df))
    assert stats["LONG"]["raw_early_triggers"] >= 1
    assert stats["LONG"]["primary_admitted"] >= 1
    assert stats["LONG"]["raw_climax_turns"] >= 1
    assert any(sig[0] == 1 for sig in tapes[h120.PRIMARY, "LONG"]["PLTR"].values())
    assert any(sig[1] == 1 for sig in tapes[h120.PRIMARY, "SHORT"]["PLTR"].values())


def test_h120_preholdout_calibration_registration_and_recover(tmp_path, monkeypatch):
    monkeypatch.setattr(h120, "PREREG", tmp_path / "prereg.json")
    monkeypatch.setattr(h120, "STAGE", tmp_path / "stage")
    monkeypatch.setattr(h120, "DOSSIER", tmp_path / "dossier.json")
    monkeypatch.setattr(h120, "SHEETS", tmp_path / "sheets")
    monkeypatch.setattr(h120, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(h120, "SYMBOLS", ("PLTR", "NVDA"))

    rows = []
    for sym in ("PLTR", "NVDA"):
        for i in range(6):
            px = 120.0 if sym == "NVDA" else 25.0
            rows.append((sym, (i + 1) * h120.MINUTE, "2025-11-03", px + 0.05, px - 0.05, px, 0.004))
    fake_tuning = h120.opening.Panel(
        tmp_path,
        pl.DataFrame(rows, schema=["symbol", "ts", "day", "h", "l", "c", "natr"], orient="row"),
        ["2025-11-03"],
        12,
    )
    monkeypatch.setattr(
        h120.h119,
        "load_panel",
        lambda split, _dst: fake_tuning if split == "tuning" else pytest.fail("holdout touched"),
    )
    h120.LEDGER.write_text(json.dumps({"K_counted_at_freeze": 500}) + "\n", encoding="utf-8")

    h120.register()
    digest = h120.verify_lock()
    prereg = h120.read(h120.PREREG)
    assert prereg["prior_cumulative_K"] == 500
    assert Decimal(
        prereg["per_symbol_min_trailing_calibration"]["NVDA"]["min_trailing_pct"]
    ) <= Decimal("0.0200")

    h120.save_once(h120.STAGE / "holdout_started.json", {"started": True, "prereg_sha256": digest})
    with pytest.raises(FileExistsError):
        h120.evaluate(1)

    # Orphan .pending without ledger row gets quarantined safely.
    pending = h120.DOSSIER.with_suffix(".json.pending")
    h120.save_once(pending, {"hypothesis_id": h120.HID})
    with pytest.raises(ValueError, match="authenticate"):
        h120.recover(h120.LEDGER, h120.DOSSIER)
    assert not pending.exists() and not h120.DOSSIER.exists()


def test_h120_causal_corporate_actions_and_cpcv_splits():
    assert h120.causal_corporate_actions([object()]) == ()
    rets = np.array([-0.005] * 47 + [0.30])
    pos, splits = h120.distinct_cpcv_split_positives(rets)
    assert splits == 56 and 0 < pos < splits


def test_nonstop_loop_stage4_refresh_and_optuna_env_no_home_leak(tmp_path):
    import duckdb
    from scripts import run_nonstop_compounding_loop as loop
    from tests.test_nonstop_compounding_loop import _seed_paper_manifests

    state_db = tmp_path / "tier0-sota-state" / "mlflow" / "optuna.db"
    state_db.parent.mkdir(parents=True, exist_ok=True)
    state_db.touch()
    extra_env, meta = loop._resolve_optuna_mlflow_env({}, home_dir=tmp_path)
    assert extra_env["TIER0_OPTUNA_STORAGE"] == f"sqlite:///{state_db}"
    assert extra_env["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:15000"
    assert extra_env["MLFLOW_TRACKING_URI"] == loop.DEFAULT_MLFLOW_TRACKING_URI
    assert meta["optuna_storage_configured"] is True
    assert meta["mlflow_tracking_uri_configured"] is True
    assert str(tmp_path) not in json.dumps(meta)

    override_env, override_meta = loop._resolve_optuna_mlflow_env(
        {"MLFLOW_TRACKING_URI": "http://127.0.0.1:5000"},
        home_dir=tmp_path,
    )
    assert override_env["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5000"
    assert override_meta["mlflow_tracking_uri_configured"] is True
    assert str(tmp_path) not in json.dumps(override_meta)

    manifests_dir = tmp_path / "manifests"
    _seed_paper_manifests(manifests_dir)
    with duckdb.connect(str(manifests_dir / "paper_lane_pa1.duckdb")) as db:
        db.execute(
            "CREATE TABLE paper_tca_fills("
            "ts_utc TEXT, account TEXT, lane_id TEXT, broker_order_id TEXT, "
            "symbol TEXT, side TEXT, session TEXT, route TEXT, protective_stop_mode TEXT, "
            "order_qty DOUBLE, filled_qty DOUBLE, decision_price DOUBLE, arrival_price DOUBLE, "
            "fill_price DOUBLE, horizon_price DOUBLE, delay_bps DOUBLE, execution_bps DOUBLE, "
            "implementation_shortfall_bps DOUBLE, commission_usd DOUBLE, commission_bps DOUBLE, "
            "borrow_fee_usd DOUBLE, borrow_bps DOUBLE, opportunity_bps DOUBLE, "
            "total_net_cost_bps DOUBLE, total_is_usd DOUBLE, borrow_tier TEXT, "
            "borrow_days INTEGER, markout_60s_bps DOUBLE, execution_id TEXT)"
        )
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    res = loop.run_compounding_iteration(
        proc_net_paths=(tcp,),
        manifest_dir=manifests_dir,
        data_root=tmp_path,
        skip_calibration=True,
        skip_reflection=True,
        skip_manifest_refresh=False,
        refresh_persymbol=True,
        dry_run=False,
        probe_services=False,
        home_dir=tmp_path,
    )
    s4 = res["stages"]["stage_4_parity_and_workflow_refresh"]
    if sys.platform == "darwin":
        # The child must inspect the real host independently of the parent fixture.
        assert res["overall_verdict"] == "FAIL"
        assert s4["status"] == "failed"
        assert s4["violations"] == ["adr0040_sim_e2e_failed"]
        assert s4["steps"]["adr0040_sim_e2e"]["stderr_tail"].endswith(
            "socket inspection unavailable"
        )
        assert s4["manifests"]["adr0040_sim_e2e"]["present"] is False
        assert not (manifests_dir / loop.ADR0040_SIM_E2E_FILENAME).exists()
    else:
        assert res["overall_verdict"] in {"PASS", "WARN"}
        assert s4["status"] in {"ok", "warn"}
    assert s4["manifests"]["tca_parity"]["present"] is True
    assert s4["manifests"]["persymbol_e2e"]["present"] is True
    assert s4["manifests"]["workflow_1000rpm"]["present"] is True
    assert (manifests_dir / "tca_parity_reconciliation_manifest.json").is_file()
    assert (manifests_dir / "persymbol_e2e_2020_2026_manifest.json").is_file()
    assert (manifests_dir / "1000rpm_lossless_workflow_manifest.json").is_file()
    assert res["compounding_totals"]["workflow_1000rpm_health"] is not None
