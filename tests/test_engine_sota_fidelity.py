"""Tests for SOTA Nautilus venue fidelity, signal-conditioned hftbacktest & append-only DuckDB."""

from __future__ import annotations

import hashlib
import inspect
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import polars as pl
import pytest
from nautilus_trader.execution import BestPriceFillModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_ml4t_and_shap_tearsheets as ml4t_ts  # noqa: E402
from scripts import run_early_mover_compounding as emc  # noqa: E402
from scripts import run_sim_backtest_tearsheet_suite as suite  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota.sim_modules import (  # noqa: E402
    RegShoRule201SsrConfig,
    ShortBorrowCtbRecallConfig,
    UsEquitiesMicrostructureFillModel,
    build_us_equities_sim_modules,
)

_NY_TZ = ZoneInfo("America/New_York")


def _build_l1_quotes_and_trades() -> tuple[pl.DataFrame, pl.DataFrame, int]:
    t0 = int(datetime(2026, 10, 14, 9, 30, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9)
    qdf = pl.DataFrame(
        {
            "t_ns": [t0 + i * 1_000_000_000 for i in range(60)],
            "bp": [100.00 + (0.04 if i >= 30 else 0.0) for i in range(60)],
            "bs": [200.0] * 60,
            "ap": [100.02 + (0.04 if i >= 30 else 0.0) for i in range(60)],
            "as": [200.0] * 60,
        }
    )
    tdf = pl.DataFrame(
        {
            "t_ns": [t0 + i * 2_000_000_000 + 500_000_000 for i in range(25)],
            "p": [100.00 if i < 15 else 100.04 for i in range(25)],
            "s": [250.0] * 25,
        }
    )
    return qdf, tdf, t0


# ---------------------------------------------------------------------------
# 1. Nautilus SOTA Venue Config, FillModel, LatencyModel & SimModules Wiring
# ---------------------------------------------------------------------------


def test_build_sota_venue_config_wires_fill_latency_ordering_and_modules() -> None:
    """build_sota_venue_config sets TCA-calibrated Fill/Latency, adaptive ordering & consumption."""
    mods = build_us_equities_sim_modules(
        ssr_config=RegShoRule201SsrConfig(prior_close_by_symbol={"NVDA": Decimal("130.00")}),
        borrow_config=ShortBorrowCtbRecallConfig(
            annual_ctb_rate_by_symbol={"NVDA": Decimal("0.005")}
        ),
    )
    v_alp = eng.build_sota_venue_config(
        venue_profile="ALPACA_PAPER_1000",
        cost_bps_per_side=eng.TCA_CALIBRATED_COST_BPS_1X,
        modules=mods,
    )
    assert v_alp.bar_adaptive_high_low_ordering is True
    assert v_alp.liquidity_consumption is True
    assert isinstance(v_alp.fill_model, UsEquitiesMicrostructureFillModel)
    assert v_alp.fill_model.stops_at_market_price is False
    assert v_alp.latency_model is not None
    assert v_alp.fee_model is not None
    assert len(v_alp.modules) == 4

    # Check TCA calibration scaling between 1x (6.87 bps) and 2x (13.74 bps) + broker latency diff
    _, _, _, meta_1x = eng.build_sota_fill_and_latency_models(
        venue_profile="ALPACA_PAPER_1000",
        cost_bps_per_side=eng.TCA_CALIBRATED_COST_BPS_1X,
    )
    _, _, _, meta_2x = eng.build_sota_fill_and_latency_models(
        venue_profile="IBKR_PAPER_4002",
        cost_bps_per_side=eng.TCA_CALIBRATED_COST_BPS_2X,
    )
    assert meta_1x["cost_bps_per_side"] == pytest.approx(6.87)
    assert meta_1x["stops_at_market_price"] is False
    _, _, _, meta_other = eng.build_sota_fill_and_latency_models(
        fill_model=BestPriceFillModel(),
        stops_at_market_price=True,
    )
    assert meta_other["stops_at_market_price"] is None  # another model decides this itself
    assert meta_2x["cost_bps_per_side"] == pytest.approx(13.74)
    assert meta_2x["prob_slippage"] > meta_1x["prob_slippage"]
    assert meta_1x["insert_latency_nanos"] > meta_2x["insert_latency_nanos"] > 0


def test_catalog_backtest_node_accepts_full_us_equities_sim_modules(tmp_path: Path) -> None:
    """run_nautilus_catalog_backtest_node streams catalog with all 4 US-equities modules."""
    t0 = int(datetime(2026, 10, 14, 9, 30, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * 1e9)
    step = disc.BAR_DURATION_NS
    rows = []
    for i in range(25):
        px = 100.0 + i * 0.15
        rows.append(
            {
                "symbol": "NVDA",
                "t_ns": t0 + i * step,
                "o": px - 0.05,
                "h": px + 0.12,
                "l": px - 0.12,
                "c": px,
                "v": 80_000.0,
            }
        )
    bars_df = pl.DataFrame(rows)
    cat_dir = tmp_path / "cat"
    suite.populate_nautilus_parquet_catalog(bars_df, cat_dir, clear_existing=True)

    rep = eng.run_nautilus_catalog_backtest_node(
        cat_dir,
        symbols=("NVDA",),
        signals_by_symbol={"NVDA": {t0 + 3 * step: 1, t0 + 20 * step: 0}},
        venue_profile="ALPACA_PAPER_1000",
        cost_bps_per_side=eng.TCA_CALIBRATED_COST_BPS_1X,
        rth_entry_mode="COLLARED_LIMIT_OTO",
        r_lock_preset="breathing_compound",
        enable_default_sim_modules=True,
    )
    fid = rep["venue_fidelity"]
    assert fid["bar_adaptive_high_low_ordering"] is True
    assert fid["liquidity_consumption"] is True
    assert fid["fill_model_class"] == "UsEquitiesMicrostructureFillModel"
    assert fid["stops_at_market_price"] is False
    assert fid["latency_model_class"] == "StaticLatencyModel"
    assert set(fid["modules"]) == {
        "PitCorporateActionsModule",
        "RegShoRule201SsrModule",
        "LuldHaltReopenModule",
        "ShortBorrowCtbRecallModule",
    }
    assert rep["unprotected_shares_count"] == 0
    assert rep["fills_total"] >= 2


def test_suite_runner_defaults_to_sota_backtest_node_profile() -> None:
    """run_sim_backtest_tearsheet_suite defaults to BacktestNode, OTO, breathing & 6.87 bps."""
    sig_emp = inspect.signature(suite.run_empirical_backtest_from_catalog)
    assert sig_emp.parameters["rth_entry_mode"].default == "COLLARED_LIMIT_OTO"
    assert sig_emp.parameters["r_lock_preset"].default == "breathing_compound"
    assert sig_emp.parameters["auto_reverse"].default is True
    assert sig_emp.parameters["auto_reentry"].default is True
    assert sig_emp.parameters["cost_bps_per_side"].default == eng.TCA_CALIBRATED_COST_BPS_1X

    args = suite._parse_args([])
    assert args.rth_entry_mode == "COLLARED_LIMIT_OTO"
    assert args.r_lock_preset == "breathing_compound"
    assert args.auto_reverse is True
    assert args.auto_reentry is True
    assert Decimal(args.cost_bps) == eng.TCA_CALIBRATED_COST_BPS_1X


@pytest.mark.parametrize(
    ("rth_entry_mode", "emulate_oto_stop", "loss_usd"),
    [
        ("COLLARED_LIMIT_OTO", False, 1_200),  # the stop sells at 94.99
        ("COLLARED_LIMIT_OTO", True, 1_400),  # our strategy sells after the minute, at 93.99
        ("MARKET", True, 1_200),  # this entry's stop is not emulated
    ],
)
def test_suite_does_not_halt_a_stock_that_trades_on(
    rth_entry_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"],
    emulate_oto_stop: bool,
    loss_usd: int,
    tmp_path: Path,
) -> None:
    """SQQQ is bought at 101 and falls to 95 in one minute. The stop sells, not a later order at 90.

    Its band is 30%, so nothing pauses it here. And a paused stock has no trades, so it has no bars
    (LULD plan, Appendix A and section VII(A)(3)).
    """
    t0 = int(datetime(2026, 9, 30, 9, 30, tzinfo=_NY_TZ).timestamp()) * 1_000_000_000
    closes = [100.0] * 20 + [101.0] * 5 + [95.0, 94.0, 93.0, 92.0, 91.0, 90.0, 90.0, 90.0]
    bars = pl.DataFrame(
        {
            "symbol": "SQQQ",
            "t_ns": [t0 + i * disc.BAR_DURATION_NS for i in range(len(closes))],
            "o": [100.0, *closes[:-1]],
            "c": closes,
            "v": [10_000.0] * 20 + [100_000.0] * 13,
        }
    ).with_columns(h=pl.max_horizontal("o", "c"), l=pl.min_horizontal("o", "c"))
    day = tmp_path / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min" / "2026-09-30"
    day.mkdir(parents=True)
    bars.write_parquet(day / "bars.parquet")
    result = suite.run_sim_backtest_tearsheet_suite(
        data_root=tmp_path,
        tearsheet_paths=(),
        log_mlflow=False,
        rth_entry_mode=rth_entry_mode,
        emulate_oto_stop=emulate_oto_stop,
    )["empirical_backtest"]
    sqqq = result["per_strategy"]["SQQQ"]
    assert sqqq["closed_positions_count"] == 1
    # near the stop's own price (99.33, sold at 99.32): -360, with a guessed halt: -2,251
    assert sqqq["pnl_total_usd"] == pytest.approx(-loss_usd, abs=100)
    assert result["venue_fidelity"]["stops_at_market_price"] is True
    assert result["venue_fidelity"]["modules"] == [
        "PitCorporateActionsModule",
        "RegShoRule201SsrModule",
        "ShortBorrowCtbRecallModule",
    ]


# ---------------------------------------------------------------------------
# 2. Signal-Conditioned hftbacktest Gate 1 (PartialFillExchange + IntpOrderLatency)
# ---------------------------------------------------------------------------


def test_hftbacktest_signal_conditioned_4tuples_partial_fill_and_latency_sweep() -> None:
    """Gate 1 accepts 3- and 4-tuples, uses PartialFillExchange & IntpOrderLatency sweep."""
    qdf, tdf, t0 = _build_l1_quotes_and_trades()
    sig_early = t0 + 3_000_000_000  # 3s in -> passive bid at 100.00 fills on 100.00 trades!
    sig_late = t0 + 40_000_000_000  # 40s in -> bid at 100.04

    # 1. 4-tuple signal-conditioned slices with PartialFillExchange + IntpOrderLatency
    rep_4 = res.evaluate_hftbacktest_multi_order_markout(
        slices=[("NVDA", qdf, tdf, sig_early), ("AMD", qdf, tdf, sig_late)],
        side="BUY",
        qty=10.0,
        partial_fill=True,
        use_intp_order_latency=True,
        include_prob_queue_sensitivity=True,
        include_latency_sensitivity=True,
        latency_sweep_ns=(100_000, 1_000_000, 10_000_000),
    )
    assert rep_4["exchange_model"] == "PartialFillExchange"
    assert rep_4["latency_model"].startswith("IntpOrderLatency(")
    assert rep_4["orders_evaluated"] == 2
    assert rep_4["signal_conditioned_orders"] == 2
    assert rep_4["passive_orders_submitted"] == 2
    assert rep_4["passive_fills"] >= 1
    assert "prob_queue_sensitivity" in rep_4
    assert "latency_sensitivity" in rep_4
    assert set(rep_4["latency_sensitivity"].keys()) == {"100000ns", "1000000ns", "10000000ns"}

    # 2. Partial fill verification: large qty > queue trade volume triggers partial fill!
    rep_part = res.evaluate_hftbacktest_queue_markout(
        qdf,
        tdf,
        symbol="NVDA",
        side="BUY",
        qty=100_000.0,  # exceeds total trade volume (~6,250) -> partial fill under PartialFill!
        entry_ts_ns=sig_early,
        partial_fill=True,
        use_intp_order_latency=True,
    )
    assert rep_part["exchange_model"] == "PartialFillExchange"
    assert rep_part["passive_filled"] is True
    assert rep_part["partially_filled"] is True
    assert 0.0 < rep_part["exec_qty"] < 100_000.0
    assert 0.0 < rep_part["fill_ratio"] < 1.0

    # 3. Backward-compatible 3-tuples still work cleanly!
    rep_3 = res.evaluate_hftbacktest_multi_order_markout(
        slices=[("NVDA", qdf, tdf)],
        side="BUY",
        include_latency_sensitivity=False,
    )
    assert rep_3["orders_evaluated"] == 1
    assert rep_3["signal_conditioned_orders"] == 0
    # ADR-0016: default exchange model is NoPartialFillExchange (partial_fill=False).
    assert rep_3["exchange_model"] == "NoPartialFillExchange"


@pytest.mark.parametrize(
    ("traded", "bid_after", "size_after", "later_ns", "filled"),
    [
        pytest.param(600.0, 10.00, 400.0, 0, False, id="counted_once"),
        pytest.param(1200.0, 9.97, 500.0, 0, True, id="through_the_bid"),
        pytest.param(1200.0, 9.97, 500.0, 1, False, id="one_nanosecond_after_the_quote"),
    ],
)
@pytest.mark.parametrize("queue_model", ["risk_adverse", "power_prob", "log_prob"])
def test_hftbacktest_trade_precedes_its_quote_update_on_equal_timestamps(
    queue_model: Literal["risk_adverse", "power_prob", "log_prob"],
    traded: float,
    bid_after: float,
    size_after: float,
    later_ns: int,
    filled: bool,
) -> None:
    """1,000 shares wait ahead of the order; a trade and the quote it caused share one time.

    The two frames store their times as different integer types.
    """
    _, _, t0 = _build_l1_quotes_and_trades()
    sec = 1_000_000_000
    quotes = pl.DataFrame(
        {
            "t_ns": [t0, t0 + 10 * sec, t0 + 40 * sec],
            "bp": [10.00, bid_after, bid_after],
            "bs": [1000.0, size_after, size_after],
            "ap": [10.02] * 3,
            "as": [1000.0] * 3,
        }
    )
    trades = pl.DataFrame({"t_ns": [t0 + 10 * sec + later_ns], "p": [10.00], "s": [traded]})
    trades = trades.with_columns(pl.col("t_ns").cast(pl.UInt64))
    rep = res.evaluate_hftbacktest_queue_markout(
        quotes,
        trades,
        symbol="NVDA",
        entry_ts_ns=t0 + 5 * sec,
        horizon_ns=20 * sec,
        queue_model=queue_model,
    )
    assert rep["passive_order_submitted"] is True
    assert rep["passive_filled"] is filled


def test_a_replay_result_from_before_the_trade_first_order_is_not_reused() -> None:
    old_digest = hashlib.sha256(b'["NVDA",1,"quotes","trades"]').hexdigest()
    assert res._l1_replay_input_sha256("NVDA", 1, "quotes", "trades") != old_digest


# ---------------------------------------------------------------------------
# 3. Append-Only Calibration DuckDB & latest_* Views (Zero DELETE FROM)
# ---------------------------------------------------------------------------


def test_calibration_duckdb_is_append_only_with_latest_views_and_legacy_migration(
    tmp_path: Path,
) -> None:
    """Multiple runs append cleanly without DELETE FROM, migrate legacy schemas & views."""
    db_path = tmp_path / "historical_extreme_mover_calibration.duckdb"

    # Seed a legacy pre-append-only DuckDB schema (missing compounding_run_id / snapshot_ts_utc)
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            CREATE TABLE mover_taxonomy (
                category VARCHAR, engine_archetype VARCHAR, scanner_category VARCHAR,
                min_trail_natr_mult DOUBLE, rules_json VARCHAR
            )
            """
        )
        con.execute("INSERT INTO mover_taxonomy VALUES ('LEGACY_CAT', 'ARCH', 'SCAN', 0.35, '{}')")
        con.execute(
            """
            CREATE TABLE per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                reference_price DOUBLE, natr_pct DOUBLE, rth_min_trailing_pct DOUBLE,
                premarket_min_trailing_pct DOUBLE, afterhours_min_trailing_pct DOUBLE,
                overnight_min_trailing_pct DOUBLE
            )
            """
        )
        con.execute(
            "INSERT INTO per_symbol_min_trailing VALUES "
            "('OLD_SYM', 'CAT', 'ARCH', 'LONG', 50.0, 0.01, 0.005, 0.006, 0.006, 0.007)"
        )

    def _manifest(run_id: str, sym: str, trail: float, ts_iso: str) -> dict[str, object]:
        return {
            "compounding_run_id": run_id,
            "generated_at_utc": ts_iso,
            "schema_version": "tier0.historical-extreme-mover-calibration.v1",
            "prewall_wall_date": disc.DISCOVERY_WALL_ISO,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": res._EXPECTED_RISK_SHA256,
            "optuna": {"n_trials": 10},
            "categorized_mover_taxonomy": res._build_categorized_taxonomy_spec(),
            "holdout_metrics": {
                "calibrated": {
                    "recall_at_k": 0.8,
                    "precision_at_k": 0.7,
                    "f1_at_k": 0.74,
                    "median_lead_minutes_to_peak": 45.0,
                    "latency_table": [
                        {
                            "trade_date": "2026-10-14",
                            "symbol": sym,
                            "is_true_extreme_mover": True,
                            "first_detect_et": "09:35",
                            "first_detect_session": "RTH",
                            "first_detect_price": 120.0,
                            "session_peak_et": "11:00",
                            "session_peak_price": 135.0,
                            "session_peak_move_pct": 12.5,
                            "lead_minutes_to_peak": 85.0,
                            "remaining_move_to_peak_pct": 10.0,
                            "peak_reversal_et": "11:05",
                            "peak_reversal_price": 133.0,
                            "category": "HIGH_MOMENTUM_EXTREME",
                            "archetype": "MOMENTUM",
                        }
                    ],
                }
            },
            "nvda_monday_premarket_e2e_replay": {
                "milestones": [
                    {
                        "event": "ENTRY",
                        "side": "LONG",
                        "timestamp_et": "04:01",
                        "timestamp_utc": ts_iso,
                        "session": "PRE_MARKET",
                        "price": 135.75,
                    }
                ]
            },
            "per_symbol_min_trailing_floor": [
                {
                    "symbol": sym,
                    "category": "HIGH_MOMENTUM_EXTREME",
                    "archetype": "MOMENTUM",
                    "preferred_side": "LONG",
                    "reference_price": 135.0,
                    "natr_pct": 0.015,
                    "rth_min_trailing_pct": trail,
                    "premarket_min_trailing_pct": trail + 0.001,
                    "afterhours_min_trailing_pct": trail + 0.001,
                    "overnight_min_trailing_pct": trail + 0.002,
                }
            ],
            "mlflow": {"logged": False, "run_id": None},
        }

    c1 = res.persist_calibration_to_duckdb(
        _manifest("run-001", "NVDA", 0.0045, "2026-10-14T12:00:00+00:00"), db_path
    )
    c2 = res.persist_calibration_to_duckdb(
        _manifest("run-002", "AMD", 0.0055, "2026-10-15T12:00:00+00:00"), db_path
    )
    assert c1["snapshot_seq"] == 1 and c2["snapshot_seq"] == 2

    with duckdb.connect(str(db_path), read_only=True) as con:
        # All historical rows preserved (legacy + run-001 + run-002) — zero DELETE FROM!
        tax_all = con.execute("SELECT COUNT(*) FROM mover_taxonomy").fetchone()
        assert tax_all is not None and tax_all[0] == 1 + 5 + 5
        mt_all = con.execute(
            "SELECT symbol, compounding_run_id FROM per_symbol_min_trailing"
        ).fetchall()
        assert [r[0] for r in mt_all] == ["OLD_SYM", "NVDA", "AMD"]
        assert [r[1] for r in mt_all] == ["legacy-pre-append-only", "run-001", "run-002"]

        lat_all = con.execute("SELECT COUNT(*) FROM early_detection_latency").fetchone()
        nvda_all = con.execute("SELECT COUNT(*) FROM nvda_monday_replay_timeline").fetchone()
        assert lat_all is not None and lat_all[0] == 2
        assert nvda_all is not None and nvda_all[0] == 2

        # latest_* views isolate ONLY the most recent compounding run (run-002)!
        latest_mt = con.execute(
            "SELECT symbol, compounding_run_id, rth_min_trailing_pct "
            "FROM latest_per_symbol_min_trailing"
        ).fetchall()
        assert latest_mt == [("AMD", "run-002", pytest.approx(0.0055))]
        latest_tax = con.execute("SELECT COUNT(*) FROM latest_mover_taxonomy").fetchone()
        latest_lat = con.execute("SELECT symbol FROM latest_early_detection_latency").fetchall()
        latest_nvda = con.execute(
            "SELECT COUNT(*) FROM latest_nvda_monday_replay_timeline"
        ).fetchone()
        assert latest_tax is not None and latest_tax[0] == 5
        assert latest_lat == [("AMD",)]
        assert latest_nvda is not None and latest_nvda[0] == 1

        # Backwards-compatible explicit-column query (as used by build_persymbol_e2e_manifest.py)
        compat = con.execute(
            "SELECT symbol, category, archetype, preferred_side, natr_pct, "
            "rth_min_trailing_pct, premarket_min_trailing_pct, "
            "afterhours_min_trailing_pct, overnight_min_trailing_pct "
            "FROM per_symbol_min_trailing"
        ).fetchall()
        assert len(compat) == 3

    # Verify zero DELETE FROM statements remain in persist_calibration_to_duckdb source
    src = inspect.getsource(res.persist_calibration_to_duckdb)
    assert "DELETE FROM" not in src


# ---------------------------------------------------------------------------
# 4. Shadow Hand-Rolled Loop Retirement Verification
# ---------------------------------------------------------------------------


def test_shadow_python_ohlc_loops_are_retired_in_favor_of_nautilus() -> None:
    """Both retired scripts route execution through NautilusTrader v2 with zero OHLC fill math."""
    # 1. generate_ml4t_and_shap_tearsheets.py: no hand-rolled nxt_low <= nxt_open * 0.98 loop,
    #    supports direct dossier return-series ingestion!
    ml4t_src = (REPO_ROOT / "scripts" / "generate_ml4t_and_shap_tearsheets.py").read_text(
        encoding="utf-8"
    )
    assert "nxt_low <= nxt_open * 0.98" not in ml4t_src
    assert "nxt_high >= nxt_open * 1.02" not in ml4t_src

    # Dossier ingestion path: when dossier provides nautilus_arm_daily_returns, ingest directly!
    dates_in = [f"2025-01-{i + 1:02d}" for i in range(4)]
    mini_rows = []
    for d in dates_in:
        for sym in ("SPY", "NVDA"):
            mini_rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "rvol_20d": 2.0,
                    "ret_1d": 0.02,
                    "coil_5d_20d_range_ratio": 1.0,
                    "next1_split_open": 100.0,
                    "next1_split_close": 101.0,
                    "next1_split_high": 102.0,
                    "next1_split_low": 99.5,
                    "next1_open_to_close_ret": 0.01,
                }
            )
    mini_df = pl.DataFrame(mini_rows)
    mock_dossier = {
        "nautilus_arm_daily_returns": {
            f"H109_A{k:02d}": {d: 0.001 * k for d in dates_in} for k in range(1, 13)
        }
    }
    dates_out, mat_out, spy_out, arm_ids = ml4t_ts.build_multiarm_daily_returns(
        mini_df, dossier=mock_dossier
    )
    assert dates_out == dates_in
    assert mat_out.shape == (4, 12)
    assert mat_out[0, 0] == pytest.approx(0.001)
    assert mat_out[0, 11] == pytest.approx(0.012)
    assert np.allclose(spy_out, 0.01)
    assert len(arm_ids) == 12

    # 2. run_early_mover_compounding.py: simulate_24x5_lossless_trailing_replay uses Nautilus!
    emc_src = inspect.getsource(emc.simulate_24x5_lossless_trailing_replay)
    assert "BacktestEngine(" in emc_src
    assert "SignalExecutionStrategy" in emc_src
    assert "b_low <= cur_stop" not in emc_src
