"""Offline tests for Per-Symbol 2020-2026 E2E Strategy Manifest & Grafana variables."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_persymbol_e2e_manifest as mod  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402


def _write_s5_day_parquet(
    day_dir: Path,
    filename: str,
    rows: list[dict[str, Any]],
) -> None:
    day_dir.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows).with_columns(pl.col("day").cast(pl.Date))
    df.write_parquet(day_dir / filename)


def test_pit_cutoff_rejects_postwall_dates_and_s5_rows(tmp_path: Path) -> None:
    with pytest.raises(disc.PreWallViolationError):
        mod.build_coverage_matrix_2020_2026(tmp_path, cutoff_iso="2026-10-16")

    with pytest.raises(disc.PreWallViolationError):
        mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2026-10-20")

    # Post-wall S5 directory must fail closed.
    bad_run = tmp_path / "research-runs" / "paper-rule-replay" / "hash1" / "run1"
    _write_s5_day_parquet(
        bad_run / "baseline" / "days" / "2026-10-16",
        "B1_AS_TRADED_REPLAYABLE__POP_PAPERLIKE.parquet",
        [
            {
                "day": date(2026, 10, 16),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "NVDA",
                "leg": "LONG",
                "gross_pnl": "120.00",
                "commissions": "2.00",
                "net_pnl": "118.00",
                "max_lock_tier": 2,
                "exit_cause": "NN_TRAIL",
                "entry_px": "100.00",
                "qty": 100,
            }
        ],
    )
    with pytest.raises(disc.PreWallViolationError):
        mod.aggregate_s5_paper_rule_replay_rows(tmp_path, s5_run_dir=bad_run)

    # Post-wall date hidden inside a pre-wall folder name must also fail closed.
    sneaky_run = tmp_path / "research-runs" / "paper-rule-replay" / "hash2" / "run2"
    _write_s5_day_parquet(
        sneaky_run / "baseline" / "days" / "2026-10-15",
        "B1_AS_TRADED_REPLAYABLE__POP_PAPERLIKE.parquet",
        [
            {
                "day": date(2026, 10, 17),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "NVDA",
                "leg": "LONG",
                "gross_pnl": "120.00",
                "commissions": "2.00",
                "net_pnl": "118.00",
                "max_lock_tier": 2,
                "exit_cause": "NN_TRAIL",
                "entry_px": "100.00",
                "qty": 100,
            }
        ],
    )
    with pytest.raises(disc.PreWallViolationError):
        mod.aggregate_s5_paper_rule_replay_rows(tmp_path, s5_run_dir=sneaky_run)


def test_zero_crypto_enforcement_allows_us_equities_and_refuses_crypto_pairs(
    tmp_path: Path,
) -> None:
    for equity in ("NVDA", "COIN", "MSTR", "SOXL", "SOXS", "USD", "SOL", "LINK", "BRK.B"):
        assert mod.is_crypto_symbol(equity) is False
        assert mod.assert_non_crypto_symbol(equity) == equity

    for crypto in (
        "BTC/USD",
        "BTC-USD",
        "BTCUSD",
        "ETH-USD",
        "ETHUSDT",
        "SOLUSD",
        "DOGE-USD",
        "BTC-PERP",
        "XRPUSDC",
    ):
        assert mod.is_crypto_symbol(crypto) is True
        with pytest.raises(ValueError, match="Crypto symbol refused"):
            mod.assert_non_crypto_symbol(crypto)

    bad_run = tmp_path / "research-runs" / "paper-rule-replay" / "hash3" / "run3"
    _write_s5_day_parquet(
        bad_run / "baseline" / "days" / "2025-04-02",
        "B1_AS_TRADED_REPLAYABLE__POP_PAPERLIKE.parquet",
        [
            {
                "day": date(2025, 4, 2),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "BTC-USD",
                "leg": "LONG",
                "gross_pnl": "50.00",
                "commissions": "1.00",
                "net_pnl": "49.00",
                "max_lock_tier": 1,
                "exit_cause": "NN_TRAIL",
                "entry_px": "80000.00",
                "qty": 1,
            }
        ],
    )
    with pytest.raises(ValueError, match="Crypto symbol refused"):
        mod.aggregate_s5_paper_rule_replay_rows(tmp_path, s5_run_dir=bad_run)


def test_coverage_matrix_2020_2026_reports_gaps_honestly(tmp_path: Path) -> None:
    lake = tmp_path / "prewall-lake"
    (lake / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023" / "2022-06-15").mkdir(parents=True)
    (lake / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023" / "2023-05-10").mkdir(parents=True)
    (lake / "alpaca-sip" / "raw" / "bars-1min" / "2024-03-04").mkdir(parents=True)
    (lake / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15").mkdir(parents=True)
    # Post-wall partition must be excluded and counted transparently.
    (lake / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-16").mkdir(parents=True)
    # Published-ORB <SYMBOL>/<YYYY-MM-DD>_<HHMM>.parquet layout + post-wall file exclusion.
    orb_nvda = lake / "published-orb" / "quotes" / "NVDA"
    orb_nvda.mkdir(parents=True)
    (orb_nvda / "2024-03-04_0936.parquet").write_bytes(b"")
    (orb_nvda / "2026-10-15_0936.parquet").write_bytes(b"")
    (orb_nvda / "2026-10-16_0936.parquet").write_bytes(b"")

    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "nautilus_bear_2022_2023_catalog_manifest.json").write_text(
        json.dumps({"instruments_count": 13, "bars_by_symbol": {"NVDA": 1000, "SPY": 1000}}),
        encoding="utf-8",
    )

    matrix = mod.build_coverage_matrix_2020_2026(tmp_path)
    assert [row["year"] for row in matrix] == [2020, 2021, 2022, 2023, 2024, 2025, 2026]
    by_yr = {row["year"]: row for row in matrix}

    assert by_yr[2020]["xnys_sessions_expected"] == 253
    assert by_yr[2021]["xnys_sessions_expected"] == 252
    assert by_yr[2022]["xnys_sessions_expected"] == 251
    assert by_yr[2023]["xnys_sessions_expected"] == 250
    assert by_yr[2024]["xnys_sessions_expected"] == 252
    assert by_yr[2025]["xnys_sessions_expected"] == 250
    assert by_yr[2026]["xnys_sessions_expected"] == 198

    # 2020 and 2021 US equities must be honestly marked MISSING with Alpaca SIP provider.
    for yr in (2020, 2021):
        assert by_yr[yr]["equities_1m_status"] == "MISSING"
        assert "Alpaca SIP" in by_yr[yr]["equities_backfill_provider"]
        assert by_yr[yr]["options_opra_status"] == "MISSING"
        assert by_yr[yr]["options_opra_bytes"] == 0
        assert "ORATS" in by_yr[yr]["options_backfill_provider"]

    # 2022 bear core 13 partial status.
    assert by_yr[2022]["equities_1m_status"] == "PARTIAL_CORE_13_ONLY"
    assert by_yr[2022]["bars_1min_bear_core_sessions"] == 1
    assert by_yr[2022]["nautilus_catalog_source"] == "nautilus-catalog-bear-2022-2023"

    # 2024 ORB L1 symbol/date scan works cleanly.
    assert by_yr[2024]["orb_l1_quotes_sessions"] == 1
    assert by_yr[2024]["orb_l1_unique_symbols"] == 1

    # 2026 excludes post-wall 2026-10-16 cleanly (1 bar dir + 1 ORB file = 2 excluded).
    assert by_yr[2026]["bars_1min_full_universe_sessions"] == 1
    assert by_yr[2026]["orb_l1_quotes_sessions"] == 1
    assert by_yr[2026]["postwall_dates_excluded_total"] == 2

    # When 2020-2021 core backfill lands, coverage upgrades to PARTIAL_CORE_13_ONLY.
    (lake / "alpaca-sip" / "raw" / "bars-1min-2020-2021" / "2020-03-16").mkdir(parents=True)
    (manifests / "prewall_2020_2021_manifest.json").write_text(
        json.dumps({"status": "BACKFILLED_OK", "symbols_count": 13}), encoding="utf-8"
    )
    matrix2 = {r["year"]: r for r in mod.build_coverage_matrix_2020_2026(tmp_path)}
    assert matrix2[2020]["equities_1m_status"] == "PARTIAL_CORE_13_ONLY"
    assert matrix2[2020]["bars_1min_core_2020_2021_sessions"] == 1
    assert matrix2[2021]["equities_1m_status"] == "MISSING"


def test_end_to_end_persymbol_manifest_s5_trailing_tearsheets_and_segregated_paper_tca(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    tearsheets = manifests / "tearsheets"
    tearsheets.mkdir(parents=True)

    # 1. Synthetic S5 PAPER_RULE_REPLAY_V1 parquet days (2024 + 2025, B1 & B2 headline arms).
    s5_run = tmp_path / "research-runs" / "paper-rule-replay" / "hashA" / "runA"
    _write_s5_day_parquet(
        s5_run / "baseline" / "days" / "2024-05-10",
        "B1_AS_TRADED_REPLAYABLE__POP_PAPERLIKE.parquet",
        [
            {
                "day": date(2024, 5, 10),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "NVDA",
                "leg": "LONG",
                "gross_pnl": "250.00",
                "commissions": "4.00",
                "net_pnl": "246.00",
                "max_lock_tier": 3,
                "exit_cause": "NN_TRAIL",
                "entry_px": "100.00",
                "qty": 50,
            },
            {
                "day": date(2024, 5, 10),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "NVDA",
                "leg": "LONG",
                "gross_pnl": "-96.00",
                "commissions": "4.00",
                "net_pnl": "-100.00",
                "max_lock_tier": 0,
                "exit_cause": "KERNEL_STOP",
                "entry_px": "100.00",
                "qty": 50,
            },
            {
                "day": date(2024, 5, 10),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "SOXS",
                "leg": "SHORT",
                "gross_pnl": "85.00",
                "commissions": "5.00",
                "net_pnl": "80.00",
                "max_lock_tier": 2,
                "exit_cause": "FLIP_FLATTEN",
                "entry_px": "25.00",
                "qty": 100,
            },
        ],
    )
    _write_s5_day_parquet(
        s5_run / "baseline" / "days" / "2025-03-14",
        "B2_LEAK_FREE_VARIANT__POP_PAPERLIKE.parquet",
        [
            {
                "day": date(2025, 3, 14),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[1],
                "symbol": "NVDA",
                "leg": "SHORT",
                "gross_pnl": "144.00",
                "commissions": "4.00",
                "net_pnl": "140.00",
                "max_lock_tier": 4,
                "exit_cause": "EOD_FLATTEN",
                "entry_px": "120.00",
                "qty": 40,
            }
        ],
    )

    # 2. Calibrated trailing floors DuckDB.
    cal_db = manifests / "historical_extreme_mover_calibration.duckdb"
    with duckdb.connect(str(cal_db)) as con:
        con.execute(
            """
            CREATE TABLE per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                reference_price DOUBLE, natr_pct DOUBLE,
                rth_min_trailing_pct DOUBLE, premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE, overnight_min_trailing_pct DOUBLE
            )
            """
        )
        con.execute(
            """
            INSERT INTO per_symbol_min_trailing VALUES
            ('NVDA', 'PREMARKET_CATALYST_LEADER', 'PREMARKET_EARLY_IGNITION', 'LONG',
             135.0, 0.0042, 0.0018, 0.0023, 0.0023, 0.0028)
            """
        )

    # 3. Full prewall 60 + Bear 2022 catalogs + Sim 60d + H109 + H110 dossiers.
    (manifests / "nautilus_full_prewall_catalog_manifest.json").write_text(
        json.dumps(
            {
                "symbols": ["NVDA", "SOXS"],
                "instruments_count": 2,
                "ranked_extreme_mover_metrics": [{"symbol": "NVDA", "mover_score": 2.95}],
            }
        ),
        encoding="utf-8",
    )
    (manifests / "nautilus_bear_2022_2023_catalog_manifest.json").write_text(
        json.dumps(
            {
                "prewall_cutoff_iso": "2026-10-15",
                "instruments_count": 2,
                "bars_written_total": 5000,
                "bars_by_symbol": {"NVDA": 2500, "SOXS": 2500},
            }
        ),
        encoding="utf-8",
    )
    (manifests / "sim_backtest_coverage_manifest.json").write_text(
        json.dumps(
            {
                "prewall_cutoff_iso": "2026-10-15",
                "nautilus_catalog": {"instruments_count": 2},
                "causal_signals": {"signal_counts_by_symbol": {"NVDA": {"long": 5, "short": 1}}},
                "empirical_backtest": {
                    "r_lock_preset": "default_tight",
                    "round_trip_trades_count": 6,
                    "win_rate": 0.6667,
                    "total_return_pct": 1.25,
                    "max_drawdown_pct": -0.85,
                    "sharpe_ratio_252": 1.45,
                    "per_strategy": {
                        "NVDA": {
                            "bars_processed": 20000,
                            "stops_attached": 6,
                            "trailing_ratchets": 14,
                            "max_lock_tier": 2,
                            "trade_returns_count": 6,
                            "closed_positions_count": 6,
                            "winning_positions": 4,
                            "losing_positions": 2,
                            "win_rate": 0.666667,
                            "pnl_total_usd": 420.5,
                            "avg_winner_usd": 160.25,
                            "avg_loser_usd": -110.25,
                            "payoff_ratio": 1.4535,
                            "profit_factor": 2.907,
                            "expectancy_usd": 70.0833,
                            "halt_triggered": False,
                        }
                    },
                },
                "mlflow": {
                    "experiment_name": "tier0-sota-sim-tearsheet-suite",
                    "experiment_id": "9",
                    "run_id": "run-sim-999",
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "prewall_h110_falsification_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H110_TEST",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 1746, "hlz_t_hurdle": 4.8051},
                "payoff_asymmetry": {
                    "symbols_traded": ["NVDA"],
                    "arm_id": "H110_BREATHING_COLLARED_LIMIT_OTO",
                    "max_lock_tier": 2,
                },
                "l1_queue_markout": {
                    "LONG": {"passive_filled": 33, "mean_markout_bps": 36.251},
                    "SHORT": {"passive_filled": 30, "mean_markout_bps": -21.889},
                    "COMBINED": {"passive_filled": 63, "mean_markout_bps": 8.565},
                },
                "holdout_six_gate": {
                    "LONG": {"verdict": "DISCARD", "gates_passed_count": 1},
                    "SHORT": {"verdict": "DISCARD", "gates_passed_count": 0},
                    "COMBINED": {"verdict": "DISCARD", "gates_passed_count": 1},
                },
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "mlflow": {
                    "experiment_name": "tier0-sota-h110-falsification",
                    "experiment_id": "11",
                    "run_id": "run-h110-111",
                },
            }
        ),
        encoding="utf-8",
    )

    # 4. Tearsheets (.html + .plotly.json).
    (tearsheets / "nautilus_prewall_bars_with_fills_NVDA.html").write_text(
        "<html>ok</html>", encoding="utf-8"
    )
    (tearsheets / "nautilus_prewall_bars_with_fills_NVDA.plotly.json").write_text(
        json.dumps({"data": [], "layout": {"title": "NVDA"}}), encoding="utf-8"
    )
    (tearsheets / "nautilus_bear2022_bars_with_fills_NVDA.html").write_text(
        "<html>bear</html>", encoding="utf-8"
    )

    # 5. Post-wall observational Paper Farm DuckDB & recent regime manifest (strictly segregated).
    (manifests / "postwall_recent_regime_manifest.json").write_text(
        json.dumps(
            {
                "strict_isolation_from_prewall_lake": True,
                "window": ["2026-10-16", "2026-11-28"],
                "generated_at_utc": "2026-11-29T04:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    pa1_db = manifests / "paper_lane_pa1.duckdb"
    with duckdb.connect(str(pa1_db)) as con:
        con.execute(
            """
            CREATE TABLE paper_tca_fills (
                ts_utc VARCHAR, symbol VARCHAR, implementation_shortfall_bps DOUBLE,
                markout_60s_bps DOUBLE, total_net_cost_bps DOUBLE,
                commission_usd DOUBLE, borrow_fee_usd DOUBLE
            )
            """
        )
        con.execute(
            """
            INSERT INTO paper_tca_fills VALUES
            ('2026-11-27T15:00:00Z', 'NVDA', 3.5, 4.2, 4.1, 0.25, 0.0),
            ('2026-11-27T15:10:00Z', 'NVDA', 5.5, 6.8, 6.1, 0.25, 0.0)
            """
        )

    doc = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    out_manifest = manifests / "persymbol_e2e_2020_2026_manifest.json"
    out_parquet = manifests / "persymbol_e2e_2020_2026_rows.parquet"
    assert out_manifest.is_file()
    assert out_parquet.is_file()

    assert doc["schema_version"] == mod.SCHEMA_VERSION
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert doc["risk_kernel_sha256"] == mod.EXPECTED_RISK_SHA256
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["crypto_excluded"] is True
    assert doc["zero_custom_html_js"] is True
    assert doc["asset_classes"] == ["US_EQUITIES", "US_OPTIONS"]

    # Verify Parquet schema, strict pre-wall isolation, and exact aggregated numbers.
    df = pl.read_parquet(out_parquet)
    assert dict(df.schema) == mod.PARQUET_ROW_SCHEMA
    assert df.filter(pl.col("postwall_observational")).height == 0
    assert df.filter(pl.col("year") > 2026).height == 0

    nvda_b1_2024 = df.filter(
        (pl.col("symbol") == "NVDA")
        & (pl.col("strategy_id") == "S5_PAPER_RULE_REPLAY_V1")
        & (pl.col("arm_id") == "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL")
        & (pl.col("year") == 2024)
        & (pl.col("leg") == "LONG")
    )
    assert nvda_b1_2024.height == 1
    row_dict = nvda_b1_2024.to_dicts()[0]
    assert row_dict["trades_count"] == 2
    assert row_dict["fills_count"] == 4
    assert row_dict["win_rate"] == pytest.approx(0.5)
    assert row_dict["net_pnl_usd"] == pytest.approx(146.0)
    assert row_dict["payoff_ratio"] == pytest.approx(2.46)
    assert row_dict["profit_factor"] == pytest.approx(2.46)
    assert row_dict["max_lock_tier_max"] == 3
    assert row_dict["rth_min_trailing_pct"] == pytest.approx(0.0018)
    assert row_dict["in_full_prewall_60"] is True
    assert row_dict["in_bear_2022_2023_13"] is True
    assert json.loads(row_dict["exit_cause_dist_json"])["NN_TRAIL"] == 1
    assert json.loads(row_dict["exit_cause_dist_json"])["KERNEL_STOP"] == 1

    # Verify Nautilus 60d row carries real per-symbol PnL & unmodified plotly JSON pointer.
    nvda_naut = df.filter(
        (pl.col("symbol") == "NVDA") & (pl.col("strategy_id") == "NAUTILUS_PREWALL_60D")
    ).to_dicts()[0]
    assert nvda_naut["net_pnl_usd"] == pytest.approx(420.5)
    assert nvda_naut["payoff_ratio"] == pytest.approx(1.4535)
    assert nvda_naut["tearsheet_html_url"].endswith("nautilus_prewall_bars_with_fills_NVDA.html")
    assert nvda_naut["tearsheet_plotly_json_path"].endswith(".plotly.json")
    assert nvda_naut["mlflow_run_id"] == "run-sim-999"

    # Verify post-wall live paper TCA and recent regime archive stay strictly segregated.
    paper_nvda = doc["postwall_paper_tca_by_symbol"]["NVDA"]
    assert paper_nvda["postwall_observational"] is True
    assert paper_nvda["segregated_from_prewall"] is True
    assert paper_nvda["fills_count"] == 2
    assert paper_nvda["mean_is_bps"] == pytest.approx(4.5)
    assert paper_nvda["lanes"] == ["PA1"]
    pw_reg = doc["postwall_recent_regime_summary"]
    assert pw_reg["available"] is True
    assert pw_reg["postwall_observational"] is True
    assert pw_reg["segregated_from_prewall"] is True
    assert pw_reg["window"] == ["2026-10-16", "2026-11-28"]

    # Verify dynamic symbol_catalog puts tearsheet+bear symbols first.
    assert doc["symbol_catalog"][0]["value"] == "NVDA"
    assert doc["symbol_catalog"][0]["has_tearsheet"] is True


def test_build_persymbol_script_has_zero_ast_grep_or_custom_ui_violations() -> None:
    src = (REPO_ROOT / "scripts" / "build_persymbol_e2e_manifest.py").read_text(encoding="utf-8")
    for forbidden in (
        "<!doctype",
        "<html",
        "<script",
        "<div",
        "import plotly",
        "from plotly",
        "import fastapi",
        "from fastapi",
        "go.figure",
        "add_trace(",
        ".to_html(",
    ):
        assert forbidden not in src.lower(), forbidden

    ast_grep = shutil.which("ast-grep")
    assert ast_grep is not None
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [
            ast_grep,
            "scan",
            "--config",
            str(REPO_ROOT / "sgconfig.yml"),
            "--threads",
            "2",
            "--json=compact",
            "scripts/build_persymbol_e2e_manifest.py",
            "scripts/run_sim_backtest_tearsheet_suite.py",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert json.loads(proc.stdout or "[]") == []


def test_grafana_dashboards_templating_and_justfile_persymbol_wiring(tmp_path: Path) -> None:
    sim_dash = json.loads(
        (
            REPO_ROOT
            / "docker"
            / "grafana"
            / "dashboards"
            / "tier0-sim-backtest-control-center.json"
        ).read_text(encoding="utf-8")
    )
    assert sim_dash["version"] == 4
    sim_vars = {v["name"]: v for v in sim_dash["templating"]["list"]}
    assert set(sim_vars) == {"account", "symbol"}
    assert sim_vars["account"]["multi"] is True and sim_vars["account"]["includeAll"] is True
    assert sim_vars["symbol"]["multi"] is True and sim_vars["symbol"]["includeAll"] is True
    sim_panels = {p["id"]: p for p in sim_dash["panels"]}
    assert 15 in sim_panels
    for pid in (11, 13):
        assert all("$account" in t["expr"] for t in sim_panels[pid]["targets"])
    assert any("$symbol" in t["expr"] for t in sim_panels[15]["targets"])

    ord_dash = json.loads(
        (
            REPO_ROOT / "docker" / "grafana" / "dashboards" / "tier0-order-presets-momentum.json"
        ).read_text(encoding="utf-8")
    )
    assert ord_dash["version"] == 2
    ord_vars = {v["name"]: v for v in ord_dash["templating"]["list"]}
    assert set(ord_vars) == {"account", "symbol"}
    ord_panels = {p["id"]: p for p in ord_dash["panels"]}
    assert "$account" in ord_panels[6]["targets"][0]["expr"]
    for pid in (7, 8, 9):
        assert all("$symbol" in t["expr"] for t in ord_panels[pid]["targets"])
    # W87 Operate-mode craft floor invariants (BAR-01..BAR-04):
    assert "All-in-One Live Ranking & Performance" in ord_dash["title"]
    for kpi_id in (1, 2, 3, 4, 5):
        kpi = ord_panels[kpi_id]
        assert kpi["type"] == "stat"
        assert len(kpi["title"]) <= 20, f"KPI {kpi_id} title risks truncation: {kpi['title']!r}"
        assert kpi["options"]["graphMode"] == "none"
    for pid, panel in ord_panels.items():
        assert panel["fieldConfig"]["defaults"].get("noValue"), f"Panel {pid} missing noValue"
    assert ord_panels[6]["type"] == "bargauge"
    assert ord_panels[6]["options"]["orientation"] == "horizontal"
    assert ord_panels[6]["options"]["displayMode"] == "basic"
    assert ord_panels[6]["targets"][0]["instant"] is True
    lane_display_names = {
        prop["value"]
        for ovr in ord_panels[6]["fieldConfig"]["overrides"]
        for prop in ovr["properties"]
        if prop.get("id") == "displayName"
    }
    assert {"PA1 ORB", "PA2 Trend", "PA3 AVWAP", "IBKR 24x5"} <= lane_display_names
    for target in ord_panels[7]["targets"]:
        assert 'symbol!=""' in target["expr"]
        assert "vector(0)" not in target["expr"]
    assert ord_panels[8]["type"] == "bargauge"
    assert ord_panels[8]["options"]["orientation"] == "horizontal"
    assert ord_panels[8]["options"]["displayMode"] == "basic"
    assert ord_panels[8]["targets"][0]["instant"] is True
    assert "topk(12," in ord_panels[8]["targets"][0]["expr"]
    assert 'symbol!=""' in ord_panels[8]["targets"][0]["expr"]
    assert "tier0_paper_farm_combined_extended_hours_protected_ratio" in json.dumps(
        ord_panels[11]["targets"]
    )
    assert "paper_only=true" in ord_panels[11]["fieldConfig"]["defaults"]["noValue"]

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "persymbol-e2e-manifest *args:" in just_text
    assert "persymbol-inspect symbol=" in just_text
    assert "persymbol-dashboard-audit backend=" in just_text
    assert "scripts/build_persymbol_e2e_manifest.py" in just_text
    assert "compose_up_wait --force-recreate grafana" in just_text

    ps_dash = json.loads(
        (
            REPO_ROOT
            / "docker"
            / "grafana"
            / "dashboards"
            / "tier0-persymbol-performance-manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert ps_dash["uid"] == "tier0-persymbol-performance-manifest"
    assert ps_dash["version"] == 1
    ps_vars = {v["name"]: v for v in ps_dash["templating"]["list"]}
    assert {"symbol", "lane", "regime", "strategy_id"}.issubset(set(ps_vars))
    assert ps_vars["symbol"]["multi"] is True and ps_vars["symbol"]["includeAll"] is True
    ps_panels = ps_dash["panels"]
    assert len(ps_panels) == 13
    assert all(p.get("type") != "text" for p in ps_panels)
    loki_panels = [p for p in ps_panels if (p.get("datasource") or {}).get("uid") == "tier0-loki"]
    assert len(loki_panels) == 1
    assert "$symbol" in loki_panels[0]["targets"][0]["expr"]
    _assert_w87_grafana_freshness_gap_visibility_unclipped_scores_and_broker_cover(
        tmp_path / "w87_grafana"
    )


def test_persymbol_manifest_ingests_h111_h112_autoreverse_and_mlflow_links(
    tmp_path: Path,
) -> None:
    """H111 and H112 (incl. COMBINED_AUTOREVERSE & Bear stress) hydrate six-gate + MLflow links."""
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "h111_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H111_TEST",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 1752, "hlz_t_hurdle": 4.8058},
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "holdout_six_gate": {
                    "LONG": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "empirical_pbo": 0.5179,
                        "falsification_1x": {"n_trades": 134, "mean_bps": -31.633, "dsr": 0.0},
                        "falsification_2x": {"mean_bps": -39.633},
                    },
                    "SHORT": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 2,
                        "empirical_pbo": 0.1964,
                        "falsification_1x": {"n_trades": 191, "mean_bps": 16.749, "dsr": 0.0},
                        "falsification_2x": {"mean_bps": 8.749},
                    },
                    "COMBINED": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 0,
                        "empirical_pbo": 0.4286,
                        "falsification_1x": {"n_trades": 325, "mean_bps": -3.2, "dsr": 0.0},
                        "falsification_2x": {"mean_bps": -11.2},
                    },
                },
                "bear_2022_2023_stress_block": {
                    "executed": True,
                    "n_trades": 280,
                    "mean_1x_bps": -13.339,
                    "win_rate_pct": 65.0,
                    "total_return_pct": -7.8029,
                    "max_drawdown_pct": -15.2301,
                },
                "mlflow": {
                    "experiment_name": "tier0-sota-h111-falsification",
                    "experiment_id": "12",
                    "run_id": "run-h111-012",
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "h112_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H112_TEST",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 1758, "hlz_t_hurdle": 4.8065},
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "auto_reverses": 24,
                "auto_reentries": 467,
                "unprotected_shares_count": 0,
                "holdout_six_gate": {
                    "LONG": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "empirical_pbo": 0.5714,
                        "falsification_1x": {"n_trades": 232, "mean_bps": -0.669, "dsr": 0.1541},
                    },
                    "SHORT": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "empirical_pbo": 0.6964,
                        "falsification_1x": {"n_trades": 398, "mean_bps": 5.61, "dsr": 0.4839},
                    },
                    "COMBINED": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "empirical_pbo": 0.6786,
                        "falsification_1x": {"n_trades": 630, "mean_bps": 3.298, "dsr": 0.0124},
                    },
                    "COMBINED_AUTOREVERSE": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "empirical_pbo": 0.6786,
                        "falsification_1x": {"n_trades": 725, "mean_bps": -12.347, "dsr": 0.0},
                    },
                },
                "bear_2022_2023_stress_block": {
                    "executed": True,
                    "n_trades": 282,
                    "mean_1x_bps": -12.507,
                    "win_rate_pct": 65.25,
                    "total_return_pct": -7.4166,
                    "max_drawdown_pct": -15.2301,
                },
                "mlflow": {
                    "experiment_name": "tier0-sota-h112-falsification",
                    "experiment_id": "13",
                    "run_id": "run-h112-013",
                },
            }
        ),
        encoding="utf-8",
    )

    doc = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    by_strat = {item["strategy_id"]: item for item in doc["strategy_six_gate_summary"]}
    assert "H111_CONFORMAL_MULTIDAY_PREWALL" in by_strat
    assert "H112_FULL_PHILOSOPHY_AUTOREVERSE" in by_strat

    h111_s = by_strat["H111_CONFORMAL_MULTIDAY_PREWALL"]
    assert h111_s["cumulative_trials_total"] == 1752
    assert h111_s["legs"]["SHORT"]["mean_1x_bps"] == pytest.approx(16.749)
    assert h111_s["bear_2022_2023_stress_block"]["n_trades"] == 280

    h112_s = by_strat["H112_FULL_PHILOSOPHY_AUTOREVERSE"]
    assert h112_s["cumulative_trials_total"] == 1758
    assert h112_s["auto_reverses"] == 24
    assert h112_s["auto_reentries"] == 467
    assert h112_s["unprotected_shares_count"] == 0
    assert "COMBINED_AUTOREVERSE" in h112_s["legs"]
    assert h112_s["legs"]["COMBINED_AUTOREVERSE"]["n_trades"] == 725

    mlf_links = doc["upstream_deep_links"]["mlflow_experiments"]
    assert mlf_links["H111_CONFORMAL_MULTIDAY_PREWALL"]["run_url"].endswith(
        "/#/experiments/12/runs/run-h111-012"
    )
    assert mlf_links["H112_FULL_PHILOSOPHY_AUTOREVERSE"]["run_url"].endswith(
        "/#/experiments/13/runs/run-h112-013"
    )


def test_caddy_sse_flush_compose_digests_and_systemd_ops_hardening() -> None:
    """Pin DuckDB SSE flush_interval, SHA-256 compose digests, and systemd guard/refresh hooks."""
    import re

    import yaml

    caddy_text = (REPO_ROOT / "docker" / "Caddyfile").read_text(encoding="utf-8")
    assert caddy_text.count("flush_interval -1") == 2

    compose = yaml.safe_load((REPO_ROOT / "docker" / "compose.sota.yml").read_text("utf-8"))
    services = compose["services"]
    for svc_name in (
        "telemetry-exporter",
        "loki",
        "prometheus",
        "ntfy",
        "alertmanager",
        "grafana",
        "tearsheets",
        "valkey",
    ):
        assert re.search(r"@sha256:[0-9a-f]{64}$", services[svc_name]["image"]), (
            f"{svc_name} image must be digest-pinned: {services[svc_name]['image']}"
        )

    guard_text = (
        REPO_ROOT / "docker" / "systemd" / "tier0-workstation-sota-guard.service"
    ).read_text(encoding="utf-8")
    assert "/usr/bin/bash scripts/preflight_resume.sh" in guard_text
    assert "/usr/bin/bash scripts/preflight_resume.sh --reconcile" in guard_text

    loop_text = (REPO_ROOT / "docker" / "systemd" / "tier0-compounding-loop.service").read_text(
        encoding="utf-8"
    )
    assert "ExecStartPost=-" in loop_text
    expected_post_cmd = (
        "scripts/build_persymbol_e2e_manifest.py "
        '--data-root "$${TIER0_DATA_ROOT:-$$HOME/sota-data}"'
    )
    assert expected_post_cmd in loop_text


def test_persymbol_manifest_hydrates_h114_and_append_only_indicator_profiles(
    tmp_path: Path,
) -> None:
    """H114 dossier + append-only latest_* indicator profile views hydrate cleanly."""
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)

    # Append-only calibration DuckDB with two snapshots (seq=0 legacy, seq=1 latest).
    cal_db = manifests / "historical_extreme_mover_calibration.duckdb"
    with duckdb.connect(str(cal_db)) as con:
        con.execute(
            """
            CREATE TABLE per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                reference_price DOUBLE, natr_pct DOUBLE,
                rth_min_trailing_pct DOUBLE, premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE, overnight_min_trailing_pct DOUBLE,
                snapshot_seq BIGINT
            )
            """
        )
        con.execute(
            """
            INSERT INTO per_symbol_min_trailing VALUES
            ('NVDA', 'OLD_CAT', 'OLD_ARCH', 'LONG', 100.0, 0.005, 0.0050, 0.006, 0.006, 0.007, 0),
            ('NVDA', 'PREMARKET_CATALYST_LEADER', 'PREMARKET_EARLY_IGNITION', 'LONG',
             135.0, 0.0042, 0.0018, 0.0023, 0.0023, 0.0028, 1)
            """
        )
        con.execute(
            """
            CREATE TABLE per_symbol_indicator_profiles (
                symbol VARCHAR, primary_bar_interval VARCHAR, confirmation_bar_interval VARCHAR,
                atr_period INTEGER, rvol_window_bars INTEGER, r_lock_preset VARCHAR,
                min_reentry_lock_tier INTEGER, reentry_cooldown_secs INTEGER,
                rth_min_trailing_pct DOUBLE, adaptive_breakeven_trigger_pct DOUBLE,
                fast_sell_non_noise_reversal_pct DOUBLE, spread_bps DOUBLE,
                ultra_liquid_tier BOOLEAN, snapshot_seq BIGINT
            )
            """
        )
        con.execute(
            """
            INSERT INTO per_symbol_indicator_profiles VALUES
            ('NVDA', '1m', '5m', 14, 15, 'default_tight', 2, 60,
             0.0018, 0.0022, 0.0018, 4.0, true, 1)
            """
        )
        con.execute(
            """
            CREATE VIEW latest_per_symbol_min_trailing AS
            SELECT * FROM per_symbol_min_trailing
            WHERE snapshot_seq = (SELECT MAX(snapshot_seq) FROM per_symbol_min_trailing)
            """
        )
        con.execute(
            """
            CREATE VIEW latest_per_symbol_indicator_profiles AS
            SELECT * FROM per_symbol_indicator_profiles
            WHERE snapshot_seq = (SELECT MAX(snapshot_seq) FROM per_symbol_indicator_profiles)
            """
        )

    (manifests / "h113_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H113_TEST",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 1764, "hlz_t_hurdle": 4.8072},
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "holdout_six_gate": {
                    "LONG": {"verdict": "DISCARD", "gates_passed_count": 1},
                    "SHORT": {"verdict": "DISCARD", "gates_passed_count": 1},
                    "COMBINED": {"verdict": "DISCARD", "gates_passed_count": 1},
                },
                "mlflow": {
                    "experiment_name": "tier0-sota-h113-falsification",
                    "experiment_id": "14",
                    "run_id": "run-h113-014",
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "h114_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H114_WAVE2_SIM_MODULES_CALIBRATED_FASTSELL_AUTOREVERSE",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 1770, "hlz_t_hurdle": 4.8079},
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "auto_reverses": 18,
                "auto_reentries": 5,
                "reentry_loser_blocks": 12,
                "fast_sell_exits": 42,
                "unprotected_shares_count": 0,
                "sim_modules_diagnostics": {
                    "active_modules": [
                        "PitCorporateActionsModule",
                        "RegShoRule201SsrModule",
                        "LuldHaltReopenModule",
                        "ShortBorrowCtbRecallModule",
                    ],
                    "ssr_triggered_events_count": 4,
                    "borrow_ctb_accruals_count": 30,
                },
                "holdout_six_gate": {
                    "LONG": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "falsification_1x": {"n_trades": 80, "mean_bps": 4.2, "dsr": 0.12},
                        "falsification_2x": {"mean_bps": -3.8},
                    },
                    "SHORT": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "falsification_1x": {"n_trades": 150, "mean_bps": 6.5, "dsr": 0.31},
                        "falsification_2x": {"mean_bps": -1.5},
                    },
                    "COMBINED": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "falsification_1x": {"n_trades": 230, "mean_bps": 5.7, "dsr": 0.22},
                        "falsification_2x": {"mean_bps": -2.3},
                    },
                    "COMBINED_AUTOREVERSE": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 1,
                        "falsification_1x": {"n_trades": 270, "mean_bps": 7.1, "dsr": 0.28},
                        "falsification_2x": {"mean_bps": -0.9},
                    },
                },
                "mlflow": {
                    "experiment_name": "tier0-sota-h114-falsification",
                    "experiment_id": "15",
                    "run_id": "run-h114-015",
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "h115_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H115_DECOUPLED_SSR_UPTICK_INVERSE_ETF_EOD_GUARD",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 1782, "hlz_t_hurdle": 4.8091},
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "auto_reverses": 6,
                "auto_reentries": 3,
                "reentry_loser_blocks": 4,
                "fast_sell_exits": 10,
                "eod_short_flattens": 14,
                "unprotected_shares_count": 0,
                "sim_modules_diagnostics": {
                    "active_modules": [
                        "PitCorporateActionsModule",
                        "RegShoRule201SsrModule",
                        "LuldHaltReopenModule",
                        "ShortBorrowCtbRecallModule",
                    ],
                    "ssr_triggered_events_count": 4,
                    "ssr_rejected_short_orders": 0,
                    "ssr_repriced_short_orders": 6,
                    "borrow_ctb_accruals_count": 0,
                },
                "holdout_six_gate": {
                    "LONG": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 3,
                        "falsification_1x": {"n_trades": 115, "mean_bps": 14.2, "dsr": 0.62},
                        "falsification_2x": {"mean_bps": 6.1},
                    },
                    "SHORT": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 2,
                        "falsification_1x": {"n_trades": 140, "mean_bps": 8.5, "dsr": 0.41},
                        "falsification_2x": {"mean_bps": 0.5},
                    },
                    "COMBINED": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 2,
                        "falsification_1x": {"n_trades": 255, "mean_bps": 11.1, "dsr": 0.52},
                        "falsification_2x": {"mean_bps": 3.0},
                    },
                    "COMBINED_AUTOREVERSE": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 2,
                        "falsification_1x": {"n_trades": 280, "mean_bps": 10.4, "dsr": 0.48},
                        "falsification_2x": {"mean_bps": 2.4},
                    },
                },
                "mlflow": {
                    "experiment_name": "tier0-sota-h115-falsification",
                    "experiment_id": "16",
                    "run_id": "run-h115-016",
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "h116_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H116_OPENING_BREADTH_EXTREME_MOVERS_V1",
                "prewall_cutoff_iso": "2026-10-15",
                "trial_accounting": {"cumulative_trials_total": 2163, "hlz_t_hurdle": 4.8478},
                "verdict": {"overall_verdict": "DISCARD", "cross_leg_promoted": False},
                "unprotected_shares_count": 0,
                "bear_2022_2023_stress_block": {
                    "executed": True,
                    "per_leg": {
                        "COMBINED": {
                            "1x": {
                                "auto_reverses_total": 0,
                                "mean_bps": -8.5478,
                                "n_trades": 2060,
                            }
                        }
                    },
                },
                "l1_queue_markout": {
                    "LONG": {"passive_fills": 11, "mean_markout_bps": 36.3427},
                    "SHORT": {"passive_fills": 7, "mean_markout_bps": 34.7586},
                    "COMBINED": {"passive_fills": 18, "mean_markout_bps": 35.7267},
                    "COMBINED_AUTOREVERSE": {"passive_fills": 18, "mean_markout_bps": 35.7267},
                },
                "holdout_six_gate": {
                    "LONG": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 0,
                        "falsification_1x": {
                            "n_trades": 360,
                            "mean_bps": -34.8936,
                            "dsr": 0.0,
                            "pbo": 0.0,
                            "spa_p": 0.4867,
                            "hac_t": -2.1676,
                        },
                        "falsification_2x": {"mean_bps": -46.7192},
                    },
                    "SHORT": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 0,
                        "falsification_1x": {
                            "n_trades": 345,
                            "mean_bps": -4.91,
                            "dsr": 0.083,
                            "pbo": 0.0,
                            "spa_p": 0.6067,
                            "hac_t": -0.3834,
                        },
                        "falsification_2x": {"mean_bps": -17.0349},
                    },
                    "COMBINED": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 0,
                        "falsification_1x": {
                            "n_trades": 705,
                            "mean_bps": -20.2208,
                            "dsr": 0.0,
                            "pbo": 0.0,
                            "spa_p": 0.9833,
                            "hac_t": -1.9111,
                        },
                        "falsification_2x": {"mean_bps": -32.1928},
                    },
                    "COMBINED_AUTOREVERSE": {
                        "verdict": "DISCARD",
                        "gates_passed_count": 0,
                        "falsification_1x": {
                            "n_trades": 705,
                            "mean_bps": -20.2208,
                            "dsr": 0.0,
                            "pbo": 0.0,
                            "spa_p": 0.9833,
                            "hac_t": -1.9111,
                            "session_counts": {"auto_reverses_total": 0},
                        },
                        "falsification_2x": {"mean_bps": -32.1928},
                    },
                },
                "mlflow": {
                    "experiment_id": "17",
                    "logged": False,
                    "run_id": None,
                    "status": "host upload pending; see h116_tracking_receipt.json for final IDs",
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "h116_tracking_receipt.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H116_OPENING_BREADTH_EXTREME_MOVERS_V1",
                "mlflow": {
                    "experiment_id": "17",
                    "experiment_name": "tier0-sota-upstream-backtest-manifest",
                    "run_id": "17629c0cc6974e6f82fa06939cebb8cb",
                },
            }
        ),
        encoding="utf-8",
    )
    h116_ts_dir = manifests / "tearsheets" / "h116"
    h116_ts_dir.mkdir(parents=True, exist_ok=True)
    (h116_ts_dir / "ml4t_holdout_COMBINED_1x.html").write_text(
        "<html>h116</html>", encoding="utf-8"
    )

    doc = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    nvda = doc["per_symbol_trailing_and_risk"]["NVDA"]
    assert nvda["category"] == "PREMARKET_CATALYST_LEADER"
    assert nvda["rth_min_trailing_pct"] == pytest.approx(0.0018)
    ip = nvda["indicator_interval_profile"]
    assert ip is not None
    assert ip["primary_bar_interval"] == "1m"
    assert ip["confirmation_bar_interval"] == "5m"
    assert ip["min_reentry_lock_tier"] == 2
    assert ip["fast_sell_non_noise_reversal_pct"] == pytest.approx(0.0018)

    by_strat = {item["strategy_id"]: item for item in doc["strategy_six_gate_summary"]}
    assert "H113_CAUSAL_DML_AUTOREVERSE" in by_strat
    assert "H114_WAVE2_SIM_MODULES_CALIB" in by_strat
    assert "H115_WAVE3_DECOUPLED_SSR_INVERSE" in by_strat
    assert "H116_OPENING_BREADTH_EXTREME_MOVERS_V1" in by_strat
    h114_s = by_strat["H114_WAVE2_SIM_MODULES_CALIB"]
    assert h114_s["cumulative_trials_total"] == 1770
    assert h114_s["auto_reverses"] == 18
    assert h114_s["auto_reentries"] == 5
    assert h114_s["reentry_loser_blocks"] == 12
    assert h114_s["fast_sell_exits"] == 42
    assert h114_s["unprotected_shares_count"] == 0
    assert len(h114_s["sim_modules_diagnostics"]["active_modules"]) == 4
    assert "COMBINED_AUTOREVERSE" in h114_s["legs"]

    h115_s = by_strat["H115_WAVE3_DECOUPLED_SSR_INVERSE"]
    assert h115_s["cumulative_trials_total"] == 1782
    assert h115_s["eod_short_flattens"] == 14
    assert h115_s["unprotected_shares_count"] == 0
    assert h115_s["sim_modules_diagnostics"]["ssr_rejected_short_orders"] == 0
    assert h115_s["sim_modules_diagnostics"]["ssr_repriced_short_orders"] == 6

    h116_s = by_strat["H116_OPENING_BREADTH_EXTREME_MOVERS_V1"]
    assert h116_s["overall_verdict"] == "DISCARD"
    assert h116_s["cross_leg_promoted"] is False
    assert h116_s["cumulative_trials_total"] == 2163
    assert h116_s["hlz_t_hurdle"] == pytest.approx(4.8478)
    assert h116_s["unprotected_shares_count"] == 0
    assert h116_s["auto_reverses"] == 0
    assert h116_s["mlflow_experiment_id"] == "17"
    assert h116_s["mlflow_run_id"] == "17629c0cc6974e6f82fa06939cebb8cb"
    assert h116_s["bear_2022_2023_stress_block"]["executed"] is True
    assert h116_s["bear_2022_2023_stress_block"]["n_trades"] == 2060
    assert h116_s["bear_2022_2023_stress_block"]["mean_1x_bps"] == pytest.approx(-8.5478)
    assert h116_s["legs"]["COMBINED"]["pbo"] == pytest.approx(0.0)
    assert h116_s["legs"]["COMBINED"]["l1_passive_filled"] == 18
    assert h116_s["legs"]["LONG"]["n_trades"] == 360
    assert h116_s["legs"]["SHORT"]["n_trades"] == 345

    mlf_links = doc["upstream_deep_links"]["mlflow_experiments"]
    assert mlf_links["H113_CAUSAL_DML_AUTOREVERSE"]["run_url"].endswith(
        "/#/experiments/14/runs/run-h113-014"
    )
    assert mlf_links["H114_WAVE2_SIM_MODULES_CALIB"]["run_url"].endswith(
        "/#/experiments/15/runs/run-h114-015"
    )
    assert mlf_links["H115_WAVE3_DECOUPLED_SSR_INVERSE"]["run_url"].endswith(
        "/#/experiments/16/runs/run-h115-016"
    )
    assert mlf_links["H116_OPENING_BREADTH_EXTREME_MOVERS_V1"]["run_url"].endswith(
        "/#/experiments/17/runs/17629c0cc6974e6f82fa06939cebb8cb"
    )
    port_ts = {item["filename"] for item in doc["upstream_deep_links"]["portfolio_tearsheets"]}
    assert "h116/ml4t_holdout_COMBINED_1x.html" in port_ts


def test_persymbol_4lane_unified_summary_provenance_and_tca_parity(
    tmp_path: Path,
) -> None:
    """Verify BacktestRunManifestV1 provenance, 4-lane join & persymbol_unified_summary.parquet."""
    manifests = tmp_path / "manifests"
    pack_dir = manifests / "tv_sota_pack"
    pack_dir.mkdir(parents=True)

    # 1. Pre-wall calibration DuckDB + H114 per_symbol dossier.
    cal_db = manifests / "historical_extreme_mover_calibration.duckdb"
    with duckdb.connect(str(cal_db)) as con:
        con.execute(
            """
            CREATE TABLE latest_per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                natr_pct DOUBLE, rth_min_trailing_pct DOUBLE, premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE, overnight_min_trailing_pct DOUBLE
            )
            """
        )
        con.execute(
            "INSERT INTO latest_per_symbol_min_trailing VALUES "
            "('NVDA', 'PREMARKET_CATALYST_LEADER', 'EARLY_IGNITION', 'LONG', "
            "0.0062, 0.0018, 0.0023, 0.0023, 0.0028)"
        )
        con.execute(
            """
            CREATE TABLE latest_per_symbol_indicator_profiles (
                symbol VARCHAR, primary_bar_interval VARCHAR, confirmation_bar_interval VARCHAR,
                atr_period INTEGER, rvol_window_bars INTEGER, r_lock_preset VARCHAR,
                min_reentry_lock_tier INTEGER, reentry_cooldown_secs INTEGER,
                rth_min_trailing_pct DOUBLE, adaptive_breakeven_trigger_pct DOUBLE,
                fast_sell_non_noise_reversal_pct DOUBLE, spread_bps DOUBLE,
                ultra_liquid_tier BOOLEAN
            )
            """
        )
        con.execute(
            "INSERT INTO latest_per_symbol_indicator_profiles VALUES "
            "('NVDA', '1m', '5m', 14, 10, 'default_tight', 2, 60, "
            "0.0018, 0.0025, 0.0018, 5.0, true)"
        )

    (manifests / "h114_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": "H114_WAVE2",
                "prewall_cutoff_iso": "2026-10-15",
                "verdict": {"overall_verdict": "DISCARD"},
                "sim_modules_diagnostics": {"active_modules": ["RegShoRule201SsrModule"]},
                "per_symbol": {
                    "NVDA": {
                        "trades_count": 12,
                        "wins_count": 8,
                        "losses_count": 4,
                        "win_rate": 0.6667,
                        "net_pnl_usd": 310.5,
                        "profit_factor": 2.1,
                        "trailing_ratchets": 5,
                        "max_lock_tier": 3,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # 2. Post-wall Paper TCA fills + supervised stops + shadow-replay parity strata.
    with duckdb.connect(str(manifests / "paper_lane_pa1.duckdb")) as con:
        con.execute(
            """
            CREATE TABLE paper_tca_fills (
                ts_utc VARCHAR, account VARCHAR, broker_order_id VARCHAR, symbol VARCHAR,
                filled_qty DOUBLE, fill_price DOUBLE, execution_bps DOUBLE, delay_bps DOUBLE,
                implementation_shortfall_bps DOUBLE, markout_60s_bps DOUBLE,
                total_net_cost_bps DOUBLE, commission_usd DOUBLE, borrow_fee_usd DOUBLE
            )
            """
        )
        con.execute(
            """
            INSERT INTO paper_tca_fills VALUES
            ('2026-11-28T15:00:00Z', 'ALPACA_PA1', 'ord-1', 'NVDA', 100.0, 130.0,
             2.0, 1.0, 3.0, 4.0, 3.2, 0.0, 0.0),
            ('2026-11-28T15:05:00Z', 'ALPACA_PA1', 'ord-2', 'NVDA', 1.0, 130.0,
             20.0, 1.0, 21.0, 1.0, 21.2, 0.0, 0.0)
            """
        )
        con.execute(
            """
            CREATE TABLE paper_supervised_stops (
                ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR,
                symbol VARCHAR, side VARCHAR, qty DOUBLE, session VARCHAR,
                protective_stop_mode VARCHAR, ref_price DOUBLE, stop_price DOUBLE,
                stop_limit_price DOUBLE, collar_bps DOUBLE, max_loss_pct DOUBLE, status VARCHAR
            )
            """
        )
        con.execute(
            """
            INSERT INTO paper_supervised_stops VALUES
            ('2026-11-28T15:00:01Z', 'ALPACA_PA1', 'L1', 'ord-1', 'NVDA', 'LONG', 100.0,
             'RTH', 'COLLARED_STOP_LIMIT_SUPERVISED', 130.0, 128.0, 127.6, 35.0, 0.015, 'ACTIVE')
            """
        )

    (manifests / "tca_parity_reconciliation_manifest.json").write_text(
        json.dumps(
            {
                "strata": [
                    {
                        "symbol": "NVDA",
                        "leg": "LONG",
                        "session_bucket": "RTH",
                        "notional_usd": 13000.0,
                        "slippage_bps_drift": -1.5,
                        "fill_rate_drift": 0.05,
                        "stop_trigger_drift": 0.0,
                        "pnl_attribution_drift": 2.0,
                        "parity_within_2x_envelope": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 3. Active Paper trailed positions + TV staged + Live Tier-1 telemetry.
    (manifests / "finos_paper_farm_performance.json").write_text(
        json.dumps(
            {
                "tv_half_auto": {
                    "active_trailed_positions": [
                        {
                            "symbol": "SNDK",
                            "account": "ALPACA_PA3",
                            "lane_id": "L3",
                            "side": "LONG",
                            "qty": 1.0,
                            "lock_tier": 2,
                            "fast_sell_armed": True,
                            "order_mode": "STOP_LIMIT",
                            "outside_rth": True,
                            "active_session": "OVERNIGHT",
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (pack_dir / "live_half_auto_tickets.json").write_text(
        json.dumps({"tickets": [{"symbol": "NVDA", "readiness": "READY_HALF_AUTO"}]}),
        encoding="utf-8",
    )
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "symbol": "NVDA",
                        "rank": 1,
                        "score": 88.5,
                        "rvol": 3.4,
                        "darkpool_trf_ratio": 0.42,
                        "calibrated_category": "PREMARKET_CATALYST_LEADER",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (manifests / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "active_session": "CLOSED",
                "generated_at_utc": "2026-11-29T17:00:00Z",
                "open_positions": [
                    {
                        "symbol": "ANT",
                        "side": "LONG",
                        "qty": 9,
                        "protected_shares": 8,
                        "unprotected_shares": 1,
                        "extended_hours_protective_stop_shares": 0,
                        "existing_stops_rule_612_compliant": False,
                        "unrealized_pl": 10.07,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    doc = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    prov = doc["provenance"]
    assert prov["schema_version"] == "tier0.backtest_run_manifest.v1"
    assert prov["risk_kernel_sha256"] == mod.EXPECTED_RISK_SHA256
    assert prov["split_config"]["prewall_cutoff"] == "2026-10-15"
    assert prov["paper_only"] is True and prov["live_execution_enabled"] is False
    assert len(prov["dataset_digest"]) >= 16

    # Verify Perold order/notional-weighted IS & stops joined in per_symbol_tca_parity.
    nvda_tca = doc["per_symbol_tca_parity"]["NVDA"]
    assert nvda_tca["postwall_observational"] is True
    assert nvda_tca["segregated_from_prewall"] is True
    assert nvda_tca["mean_is_bps"] == pytest.approx(12.0)
    assert nvda_tca["notional_weighted_is_bps"] < 4.0
    assert nvda_tca["supervised_stops"]["stops_count"] == 1
    assert nvda_tca["supervised_stops"]["rule_612_compliant"] is True
    assert nvda_tca["parity_within_2x_envelope"] is True

    assert doc["per_symbol_live_tier1"]["ANT"]["unprotected_shares"] == 1.0
    assert doc["per_symbol_live_tier1"]["ANT"]["rule_612_compliant"] is False
    assert doc["per_symbol_active_paper_positions"]["SNDK"]["max_lock_tier"] == 2
    assert doc["per_symbol_tv_staged"]["NVDA"]["movers_rank"] == 1

    summary_path = manifests / "persymbol_unified_summary.parquet"
    assert summary_path.is_file()
    sdf = pl.read_parquet(summary_path)
    assert dict(sdf.schema) == mod.UNIFIED_SUMMARY_SCHEMA
    assert sdf.height == 3  # ANT, NVDA, SNDK (1 row per symbol across all 4 lanes)
    assert sdf.filter(~pl.col("sim_prewall_only")).height == 0
    assert sdf.filter(~pl.col("paper_postwall_observational")).height == 0

    nvda_s = sdf.filter(pl.col("symbol") == "NVDA").to_dicts()[0]
    assert nvda_s["primary_bar_interval"] == "1m"
    assert nvda_s["atr_period"] == 14
    assert nvda_s["h114_sim_modules_active"] is True
    assert nvda_s["sim_net_pnl_usd"] == pytest.approx(310.5)
    assert nvda_s["paper_notional_weighted_is_bps"] < 4.0
    assert nvda_s["tv_staged_tickets_count"] == 1
    assert nvda_s["tv_movers_rank"] == 1

    ant_s = sdf.filter(pl.col("symbol") == "ANT").to_dicts()[0]
    assert ant_s["live_tier1_has_position"] is True
    assert ant_s["live_tier1_unprotected_shares"] == pytest.approx(1.0)
    assert ant_s["live_tier1_rule_612_compliant"] is False
    sndk_s = sdf.filter(pl.col("symbol") == "SNDK").to_dicts()[0]
    assert sndk_s["assigned_paper_account"] == "ALPACA_PA3"  # active paper owner, not live/TCA
    assert sndk_s["assigned_paper_lane"] == "L3_AVWAP_TIGHT_LOCK"


def test_h117_safety_rejection_preserves_tuning_scope_and_unmeasured_holdout(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    strategy = "H117_EXTREME_MOVER_ASYMMETRIC_VOL_TRAIL_CLIMAX_AUTOREVERSE_V1"
    coverage = {"executed": False, "sessions_evaluated": 0, "window": ["2025-11-11", "2026-10-15"]}
    skipped = {
        "executed": False,
        "reason": "tuning coverage",
        "gates_passed_count": None,
        "six_gates": None,
    }
    books = {
        leg: {"1x": skipped, "2x": skipped}
        for leg in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE")
    }
    receipts = {"tuning_protective_coverage_witness.json": "a" * 64}
    dossier = {
        "schema_version": "tier0.h117.dossier.v1",
        "hypothesis_id": strategy,
        "verdict": "DISCARD",
        "disposition": "TUNING_REJECTED_PROTECTIVE_COVERAGE",
        "selected_arm": "selective",
        "headline_scope": "Selected arm, tuning AR 1x",
        "holdout_coverage": coverage,
        "holdout_six_gate": books,
        "tuning_six_gate_1x": {"LONG": {"gates_passed_count": 3, "n_trades": 100}},
        "auto_reverses_total": 410,
        "auto_reentries_total": 0,
        "unprotected_shares_count": 4350,
        "payoff_ratio": 0.871624,
        "bear_stress": {
            "executed": False,
            "sessions_evaluated": 0,
            "source_sessions": 501,
            "books": books,
        },
        "trial_accounting": {"cumulative_K_after": 2388},
        "forensic_receipts": receipts,
    }
    (manifests / "h117_prewall_dossier.json").write_text(json.dumps(dossier), encoding="utf-8")
    mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    doc = json.loads((manifests / "persymbol_e2e_2020_2026_manifest.json").read_bytes())
    assert doc["strategies_present"] == [strategy]
    (summary,) = doc["strategy_six_gate_summary"]
    assert summary["strategy_id"] == strategy
    assert summary["overall_verdict"] == "DISCARD"
    assert summary["cross_leg_promoted"] is False
    assert summary["disposition"] == dossier["disposition"]
    assert summary["headline_scope"] == dossier["headline_scope"]
    assert summary["holdout_coverage"] == coverage
    assert summary["cumulative_trials_total"] == 2388
    assert summary["auto_reverses"] == 410 and summary["auto_reentries"] == 0
    assert summary["payoff_ratio"] == pytest.approx(0.871624)
    assert summary["unprotected_shares_count"] == 4350
    assert summary["bear_2022_2023_stress_block"]["executed"] is False
    assert summary["bear_2022_2023_stress_block"]["n_trades"] is None
    assert summary["forensic_receipts"] == receipts
    assert summary["mlflow_run_id"] is None and summary["mlflow_experiment_id"] is None
    assert strategy not in doc["upstream_deep_links"]["mlflow_experiments"]
    assert set(summary["legs"]) == set(books)
    for leg in summary["legs"].values():
        assert leg["verdict"] == "NOT_EVALUATED_HOLDOUT"
        assert leg["gates_passed_count"] is None and leg["n_trades"] is None
        assert leg["mean_1x_bps"] is None and leg["mean_2x_bps"] is None
    assert doc["parquet_rows_count"] == 0  # No synthetic per-symbol trades for a portfolio dossier.


def test_verified_proxy_and_situation_lane_match_in_catalog_and_parquet(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    calibration = [
        {"symbol": "NVDA", "preferred_side": "SHORT", "natr_pct": 0.015},  # tight beats high RVOL
        {"symbol": "SPY", "natr_pct": 0.030},  # wide requires strictly greater
        {"symbol": "SOXX", "natr_pct": 0.0300004},  # unrounded > 0.030 routes to L1_ORB_BURST
        {"symbol": "TSLA", "preferred_side": "SHORT", "natr_pct": 0.01},
        {"symbol": "SQQQ", "preferred_side": "LONG", "natr_pct": 0.05},
    ]
    (manifests / "historical_extreme_mover_calibration_manifest.json").write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "per_symbol_min_trailing_floor": calibration,
            }
        ),
        encoding="utf-8",
    )
    movers = [
        {"symbol": "NVDA", "rvol_normalized": 4},
        {"symbol": "QQQ", "rvol_normalized": 3, "rvol": 1},
        {"symbol": "TSLA", "session": "OVERNIGHT"},  # overnight short overrides tight NATR
        {"symbol": "SOXS", "origin": "INVERSE_HEDGE_SOXX", "natr_pct": 0.05},
        {"symbol": "UNMAPPED"},
    ]
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({"entries": movers}), encoding="utf-8"
    )
    (manifests / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "active_trailed_positions": [
                    {"symbol": "CONFLICT", "account": "ALPACA_PA1", "qty": 1},
                    {"symbol": "CONFLICT", "account": "ALPACA_PA3", "qty": 1},
                ]
            }
        ),
        encoding="utf-8",
    )
    mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    doc = json.loads((manifests / "persymbol_e2e_2020_2026_manifest.json").read_bytes())
    assert doc["strategy_six_gate_summary"] == doc["strategies_present"] == []
    catalog = {r["value"]: r for r in doc["symbol_catalog"]}
    rows = pl.read_parquet(manifests / "persymbol_unified_summary.parquet").to_dicts()
    fields = (
        "long_proxy",
        "short_proxy",
        "long_leverage",
        "short_leverage",
        "leverage",
        "max_proxy_leverage",
        "assigned_paper_lane",
        "assigned_paper_account",
    )
    assert {r["symbol"] for r in rows} == set(catalog)
    for row in rows:
        assert tuple(row[k] for k in fields) == tuple(catalog[row["symbol"]][k] for k in fields)
    assert tuple(catalog["NVDA"][k] for k in fields[:6]) == ("NVDL", "NVDS", 2.0, 1.5, 1.5, 2.0)
    assert tuple(catalog["QQQ"][k] for k in fields[:6]) == ("TQQQ", "SQQQ", 3.0, 3.0, 3.0, 3.0)
    assert tuple(catalog["UNMAPPED"][k] for k in fields[:6]) == (None, None, 1.0, 1.0, 1.0, 1.0)
    assert {
        sym: (r["assigned_paper_lane"], r["assigned_paper_account"]) for sym, r in catalog.items()
    } == {
        "NVDA": ("L3_AVWAP_TIGHT_LOCK", "ALPACA_PA3"),
        "SQQQ": ("L1_ORB_BURST", "ALPACA_PA1"),
        "SOXS": ("L3_AVWAP_TIGHT_LOCK", "ALPACA_PA3"),
        "SOXX": ("L1_ORB_BURST", "ALPACA_PA1"),
        "QQQ": ("L1_ORB_BURST", "ALPACA_PA1"),
        "SPY": ("L2_STRUCTURAL_TREND", "ALPACA_PA2"),
        "UNMAPPED": ("L2_STRUCTURAL_TREND", "ALPACA_PA2"),
        "TSLA": ("IBKR_SMART_24X5", "IBKR_DU_4002"),
        "CONFLICT": (None, None),
    }


def test_h117_evaluated_books_keep_costs_and_tracking_separate(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    gates = dict.fromkeys(mod.H117_CANONICAL_GATES, True)
    one = {
        "six_gates": gates,
        "gates_passed_count": 6,
        "n_trades": 52,
        "falsification": {"n_trades": 52, "mean_bps": 2.5, "pbo": 0.0},
        "l1_markout": {"passive_fills": 7, "mean_markout_bps": 1.1},
    }
    two = {
        "six_gates": {**gates, "2_return_positive": False},
        "gates_passed_count": 5,
        "falsification": {"n_trades": 52, "mean_bps": -1.5},
    }
    books = dict.fromkeys(
        ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE"),
        {
            "1x": one,
            "2x": two,
        },
    )
    (manifests / "h117_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": mod.H117_STRATEGY_ID,
                "prewall_cutoff_iso": "2026-10-15",
                "verdict": "DISCARD",
                "holdout_six_gate": books,
                "holdout_coverage": {"sessions": 8, "window": ["2025-11-11", "2026-10-15"]},
                "bear_stress": {"coverage": {"sessions": 5}, "books": books},
                "mlflow": {"experiment_id": "17", "run_id": "recorded-run"},
            }
        ),
        encoding="utf-8",
    )
    doc = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    (summary,) = doc["strategy_six_gate_summary"]
    leg = summary["legs"]["COMBINED_AUTOREVERSE"]
    assert leg["verdict"] == "DISCARD"
    assert leg["gates_passed_count"] == 5
    assert leg["gates_passed_by_cost"] == {"1x": 6, "2x": 5}
    assert (leg["n_trades"], leg["mean_1x_bps"], leg["mean_2x_bps"]) == (52, 2.5, -1.5)
    assert leg["pbo"] == 0.0 and leg["l1_passive_filled"] == 7
    bear = summary["bear_2022_2023_stress_block"]
    assert (bear["executed"], bear["n_trades"], bear["mean_1x_bps"]) == (True, 52, 2.5)
    assert doc["upstream_deep_links"]["mlflow_experiments"][summary["strategy_id"]][
        "run_url"
    ].endswith("/experiments/17/runs/recorded-run")

    # Earlier PIT cutoff must exclude H117 from both summary and strategies_present.
    doc_early = mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2025-10-31")
    assert doc_early["strategy_six_gate_summary"] == []
    assert doc_early["strategies_present"] == []


def test_h117_fails_closed_against_forged_verdict_or_non_canonical_gates(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    # 1. Verdict-only dossier cannot self-promote.
    (manifests / "h117_prewall_dossier.json").write_text(
        json.dumps({"verdict": "PROMOTE"}), encoding="utf-8"
    )
    doc1 = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    (sum1,) = doc1["strategy_six_gate_summary"]
    assert sum1["cross_leg_promoted"] is False
    assert sum1["overall_verdict"] == "UNVERIFIED"
    assert all(leg["verdict"] == "UNVERIFIED" for leg in sum1["legs"].values())

    # 2. Six non-canonical keys cannot pass a leg as PROMOTE.
    bogus_gates = dict.fromkeys(("a", "b", "c", "d", "e", "f"), True)
    bogus_book = {"1x": {"six_gates": bogus_gates}, "2x": {"six_gates": bogus_gates}}
    (manifests / "h117_prewall_dossier.json").write_text(
        json.dumps(
            {
                "hypothesis_id": mod.H117_STRATEGY_ID,
                "verdict": "PROMOTE",
                "constraints": {
                    "six_gates_every_holdout_book_cost": True,
                    "no_uncovered_shares": True,
                },
                "holdout_six_gate": dict.fromkeys(mod.H117_REQUIRED_BOOKS, bogus_book),
            }
        ),
        encoding="utf-8",
    )
    doc2 = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    (sum2,) = doc2["strategy_six_gate_summary"]
    assert sum2["cross_leg_promoted"] is False
    assert sum2["overall_verdict"] == "UNVERIFIED"
    assert all(leg["verdict"] == "UNVERIFIED" for leg in sum2["legs"].values())


def test_persymbol_e2e_manifest_top_level_integer_counts(tmp_path: Path, capsys) -> None:
    """Top-level postwall/parity/live/tv symbol counts must always be ints, never None."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    doc = mod.build_persymbol_e2e_manifest(data_root=tmp_path)
    for key, dict_key in (
        ("postwall_paper_tca_symbols", "postwall_paper_tca_by_symbol"),
        ("tca_parity_symbols", "per_symbol_tca_parity"),
        ("live_tier1_symbols", "per_symbol_live_tier1"),
        ("tv_staged_symbols", "per_symbol_tv_staged"),
    ):
        assert isinstance(doc[key], int) and not isinstance(doc[key], bool)
        assert doc[key] == len(doc[dict_key]) == 0

    (manifests / "tca_parity_reconciliation_manifest.json").write_text(
        json.dumps(
            {
                "strata": [
                    {"symbol": "SOXL", "slippage_bps_drift": 1.2, "notional_usd": 1000.0},
                    {"symbol": "TQQQ", "slippage_bps_drift": -0.5, "notional_usd": 500.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    (manifests / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps({"open_positions": [{"symbol": "SOXL", "qty": 1, "side": "LONG"}]}),
        encoding="utf-8",
    )
    tv_pack = manifests / "tv_sota_pack"
    tv_pack.mkdir()
    (tv_pack / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [{"symbol": "SOXL"}, {"symbol": "NVDA"}, {"symbol": "SNDK"}]}),
        encoding="utf-8",
    )

    rc = mod.main(["--data-root", str(tmp_path)])
    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    written_doc = json.loads(
        (manifests / "persymbol_e2e_2020_2026_manifest.json").read_text(encoding="utf-8")
    )
    for key in (
        "postwall_paper_tca_symbols",
        "tca_parity_symbols",
        "live_tier1_symbols",
        "tv_staged_symbols",
    ):
        assert isinstance(written_doc[key], int)
        assert written_doc[key] == stdout_doc[key]
    assert written_doc["tca_parity_symbols"] == 2
    assert written_doc["live_tier1_symbols"] == 1
    assert written_doc["tv_staged_symbols"] == 3


def test_persymbol_e2e_manifest_nonzero_distinct_counts_with_s5_and_duckdb_replay(
    tmp_path: Path, capsys
) -> None:
    """Non-empty S5 Parquet + PA1/PA2 DuckDB + parity + live Tier-1 + TV staged yield exact ints."""
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)

    # 1. Synthetic S5 pre-wall Parquet replay (1 row, strictly pre-wall).
    s5_run = tmp_path / "research-runs" / "paper-rule-replay" / "hash_cnt" / "run_cnt"
    _write_s5_day_parquet(
        s5_run / "baseline" / "days" / "2024-05-10",
        "B1_AS_TRADED_REPLAYABLE__POP_PAPERLIKE.parquet",
        [
            {
                "day": date(2024, 5, 10),
                "arm_key": mod.DEFAULT_S5_HEADLINE_ARMS[0],
                "symbol": "NVDA",
                "leg": "LONG",
                "gross_pnl": "120.00",
                "commissions": "2.00",
                "net_pnl": "118.00",
                "max_lock_tier": 2,
                "exit_cause": "NN_TRAIL",
                "entry_px": "100.00",
                "qty": 50,
            }
        ],
    )

    # 2. Synthetic PA1 + PA2 DuckDBs -> 3 symbols in postwall_paper_tca_by_symbol.
    with duckdb.connect(str(manifests / "paper_lane_pa1.duckdb")) as con:
        con.execute(
            """
            CREATE TABLE paper_tca_fills (
                ts_utc VARCHAR, symbol VARCHAR, implementation_shortfall_bps DOUBLE,
                markout_60s_bps DOUBLE, total_net_cost_bps DOUBLE,
                commission_usd DOUBLE, borrow_fee_usd DOUBLE
            )
            """
        )
        con.execute(
            """
            INSERT INTO paper_tca_fills VALUES
            ('2026-11-28T15:00:00Z', 'NVDA', 2.5, 4.0, 3.0, 0.25, 0.0),
            ('2026-11-28T15:05:00Z', 'SOXL', 4.5, 1.5, 5.0, 0.25, 0.0)
            """
        )
    with duckdb.connect(str(manifests / "paper_lane_pa2.duckdb")) as con:
        con.execute(
            """
            CREATE TABLE paper_tca_fills (
                ts_utc VARCHAR, symbol VARCHAR, implementation_shortfall_bps DOUBLE,
                markout_60s_bps DOUBLE, total_net_cost_bps DOUBLE,
                commission_usd DOUBLE, borrow_fee_usd DOUBLE
            )
            """
        )
        con.execute(
            """
            INSERT INTO paper_tca_fills VALUES
            ('2026-11-28T16:00:00Z', 'SNDK', 3.0, 2.0, 3.5, 0.15, 0.0)
            """
        )
        con.execute(
            """
            CREATE TABLE paper_supervised_stops (
                ts_utc VARCHAR, broker_order_id VARCHAR, symbol VARCHAR, session VARCHAR,
                protective_stop_mode VARCHAR, collar_bps DOUBLE, max_loss_pct DOUBLE, status VARCHAR
            )
            """
        )
        con.execute(
            """
            INSERT INTO paper_supervised_stops VALUES
            ('2026-11-28T16:00:01Z', 'ord-sndk-1', 'SNDK', 'RTH',
             'COLLARED_STOP_LIMIT_SUPERVISED', 35.0, 0.015, 'ACTIVE')
            """
        )

    # 3. Parity adds TQQQ -> 4 symbols in per_symbol_tca_parity (NVDA, SNDK, SOXL, TQQQ).
    (manifests / "tca_parity_reconciliation_manifest.json").write_text(
        json.dumps(
            {
                "strata": [
                    {"symbol": "SOXL", "slippage_bps_drift": 1.1, "notional_usd": 1000.0},
                    {"symbol": "TQQQ", "slippage_bps_drift": -0.4, "notional_usd": 500.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    # 4. Live Tier-1 -> 2 symbols (NVDA, AMD).
    (manifests / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "open_positions": [
                    {"symbol": "NVDA", "qty": 4, "side": "LONG"},
                    {"symbol": "AMD", "qty": 6, "side": "LONG"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # 5. TV staged -> 5 symbols (SOXL, NVDA, SNDK, TQQQ, AMD).
    tv_pack = manifests / "tv_sota_pack"
    tv_pack.mkdir(parents=True)
    (tv_pack / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "presets": [
                    {"symbol": "SOXL"},
                    {"symbol": "NVDA"},
                    {"symbol": "SNDK"},
                    {"symbol": "TQQQ"},
                    {"symbol": "AMD"},
                ]
            }
        ),
        encoding="utf-8",
    )

    rc = mod.main(["--data-root", str(tmp_path)])
    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    written_doc = json.loads(
        (manifests / "persymbol_e2e_2020_2026_manifest.json").read_text(encoding="utf-8")
    )
    expected = {
        "postwall_paper_tca_symbols": ("postwall_paper_tca_by_symbol", 3),
        "tca_parity_symbols": ("per_symbol_tca_parity", 4),
        "live_tier1_symbols": ("per_symbol_live_tier1", 2),
        "tv_staged_symbols": ("per_symbol_tv_staged", 5),
    }
    for count_key, (map_key, exp_n) in expected.items():
        assert type(written_doc[count_key]) is int
        assert written_doc[count_key] == exp_n
        assert written_doc[count_key] == len(written_doc[map_key])
        assert stdout_doc[count_key] == exp_n

    rows_df = pl.read_parquet(manifests / "persymbol_e2e_2020_2026_rows.parquet")
    assert written_doc["parquet_rows_count"] == rows_df.height == 1
    assert rows_df.filter(pl.col("postwall_observational")).height == 0


def _assert_w87_grafana_freshness_gap_visibility_unclipped_scores_and_broker_cover(
    tmp_path: Path,
) -> None:
    """P1-6 & P2-3: freshness guards, gap visibility, >100 autoscale, and broker cover."""
    import math
    from datetime import UTC, datetime, timedelta

    from tier0_sota.live import performance as perf

    ord_dash = json.loads(
        (
            REPO_ROOT / "docker" / "grafana" / "dashboards" / "tier0-order-presets-momentum.json"
        ).read_text(encoding="utf-8")
    )
    assert ord_dash["refresh"] == "15s"
    assert ord_dash["time"] == {"from": "now-1h", "to": "now"}
    dash_text = json.dumps(ord_dash)
    assert "[30m]" not in dash_text, "Stale 30m carry-forward must be removed"
    assert "last_over_time" not in dash_text

    ord_panels = {p["id"]: p for p in ord_dash["panels"]}
    for pid, panel in ord_panels.items():
        no_val = str(panel["fieldConfig"]["defaults"].get("noValue") or "")
        assert no_val and no_val != "0", f"Panel {pid} must show explicit stale state, not 0"
        if panel["type"] == "timeseries":
            assert panel["fieldConfig"]["defaults"]["custom"]["spanNulls"] is False
        for target in panel["targets"]:
            assert "<= 120" in target["expr"], f"Panel {pid} missing 120s freshness guard"

    # P1-6: Panel 8 & 9 avoid many-to-many `and on(...)` collisions & dedup by latest batch/symbol
    p8_expr = ord_panels[8]["targets"][0]["expr"]
    assert "and on(symbol," not in p8_expr
    assert "tier0_momentum_batch_epoch_seconds" in p8_expr
    assert "on(symbol) group_left() max by (symbol)" in p8_expr
    p9_expr_a = ord_panels[9]["targets"][0]["expr"]
    assert "and on(symbol, category)" not in p9_expr_a
    assert "and on(symbol, session)" in p9_expr_a
    # P2-3: Panel 8 autoscales above 100 (no max=100 saturation)
    assert "max" not in ord_panels[8]["fieldConfig"]["defaults"]

    # P1-6 & P1-08: Panel 11 distinguishes ratios, preserves micro decimals, and uses calc 'last'
    p11_legends = {t.get("legendFormat") for t in ord_panels[11]["targets"]}
    assert "Ext-Hrs Order History Ratio" in p11_legends
    assert "Broker Cover Ratio" in p11_legends
    assert "Broker Unprotected Shares" in p11_legends
    assert ord_panels[11]["options"]["legend"]["calcs"] == ["last"]
    p11_ovs = {ov["matcher"]["options"]: dict(ov["properties"]) for ov in []}
    for ov in ord_panels[11]["fieldConfig"]["overrides"]:
        p11_ovs[ov["matcher"]["options"]] = {pr["id"]: pr["value"] for pr in ov["properties"]}
    assert p11_ovs["Broker Cover Ratio"]["decimals"] >= 5
    assert p11_ovs["Broker Unprotected Shares"]["decimals"] >= 6
    assert "tier0_paper_farm_broker_protected_shares_ratio" in json.dumps(ord_panels[11]["targets"])

    # Verify performance.py emits physically isolated pure-PAPER projection, batch epoch, and NaN
    # when broker cover proof is absent/stale/contradictory.
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    now_dt = datetime.now(UTC)
    agg = perf.PaperPerformanceAggregator(manifests)
    m_absent = agg.aggregate(now_utc=now_dt)
    pure_paper = json.loads(
        (manifests / perf.PAPER_LANES_ONLY_PERFORMANCE_MANIFEST_FILENAME).read_text(
            encoding="utf-8"
        )
    )
    assert pure_paper["schema_version"] == perf.PAPER_LANES_ONLY_PERFORMANCE_SCHEMA
    # P1-04: missing lane statuses MUST yield provenance_verified=False & paper_only=False
    assert pure_paper["provenance_verified"] is False
    assert pure_paper["paper_only"] is False
    assert pure_paper["live_execution_enabled"] is False
    assert pure_paper["order_eligible"] is False

    # Seed clean affirmative IBKR + Alpaca statuses for broker coverage reconciliation checks
    def _seed_ibkr(
        *, unprot: int = 0, total_native: int = 0, copied: bool = False, obs_ts: str | None = None
    ) -> None:
        (manifests / "ibkr_du_4002_live_automation_status.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": now_dt.isoformat(),
                    "unprotected_shares_count_at_utc": obs_ts or now_dt.isoformat(),
                    "submitter_telemetry_copied": copied,
                    "environment": "PAPER",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "account_alias": "IBKR_DU_4002",
                    "account_id": "DU4002",
                    "ready": True,
                    "tcp_reachable": True,
                    "worker_active": True,
                    "worker_heartbeat_utc": obs_ts or now_dt.isoformat(),
                    "native_submitter_wired": True,
                    "native_covered_shares": total_native,
                    "enforceable_managed_covered_shares": 0,
                    "unprotected_shares_count": unprot,
                }
            ),
            encoding="utf-8",
        )
        (manifests / "paper_farm_execution_status.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": now_dt.isoformat(),
                    "environment": "PAPER",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "status": "SUPERVISING",
                    "active_positions": [
                        {"account": "ALPACA_PA1", "symbol": "NVDA", "paper_only": True}
                    ],
                    "active_positions_count": 1,
                }
            ),
            encoding="utf-8",
        )

    assert "live_tier1_telemetry" not in pure_paper
    assert "live_1share_performance" not in pure_paper
    assert "live_lane_performance" not in pure_paper

    def _collect_broker_cov(m_doc: dict[str, Any]) -> tuple[float, float]:
        reg, _ = perf.export_prometheus_metrics(m_doc)
        vals = {
            s.name: s.value
            for mf in reg.collect()
            for s in mf.samples
            if s.name
            in {
                "tier0_paper_farm_broker_protected_shares_ratio",
                "tier0_paper_farm_broker_unprotected_shares_count",
            }
        }
        return (
            vals["tier0_paper_farm_broker_protected_shares_ratio"],
            vals["tier0_paper_farm_broker_unprotected_shares_count"],
        )

    r_abs, u_abs = _collect_broker_cov(m_absent)
    assert math.isnan(r_abs) and math.isnan(u_abs)

    _seed_ibkr()

    # Stale (>180s) broker coverage -> NaN
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": (now_dt - timedelta(minutes=20)).isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 10,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": True,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
            }
        ),
        encoding="utf-8",
    )
    r_stale, u_stale = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_stale) and math.isnan(u_stale)

    # Contradictory (unprot=0 but all_shares_protected=False) -> NaN
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 10,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": False,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
            }
        ),
        encoding="utf-8",
    )
    r_contra, u_contra = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_contra) and math.isnan(u_contra)

    # Fractional uncovered (0 whole + 0.25 fractional + all_shares_protected=False) -> ratio=0.0
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0.25",
                "all_shares_protected": False,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "whole_shares": 0,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "fractional_unprotected_qty": "0.25",
                        "position_qty": "0.25",
                        "orders_readable": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _seed_ibkr()
    r_frac, u_frac = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert r_frac == pytest.approx(0.0) and u_frac == pytest.approx(0.25)

    # P1-07: tiny fractional gap 0.0000001 MUST NOT round away to ratio=1.0, gap=0.0
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 1,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0.0000001",
                "all_shares_protected": False,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "whole_shares": 1,
                        "natively_protected_shares": 1,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "fractional_unprotected_qty": "0.0000001",
                        "position_qty": "1.0000001",
                        "orders_readable": True,
                        "resting_stop_shares": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_micro, u_micro = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert r_micro < 1.0 and u_micro == pytest.approx(1e-7)

    # P1-07: share_protection_table row key unprotected_shares_count mismatch -> NaN
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 10,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "all_shares_protected": True,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {"account": "ALPACA_PA1", "whole_shares": 10, "unprotected_shares_count": 2}
                ],
            }
        ),
        encoding="utf-8",
    )
    r_tbl_bad, _ = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_tbl_bad)

    # P1-08: Alpaca 2 uncovered + IBKR 1 uncovered -> reconciled total 3
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 10,
                "unprotected_shares_count": 2,
                "fractional_unprotected_qty": "0",
                "all_shares_protected": False,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "whole_shares": 10,
                        "natively_protected_shares": 8,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 2,
                        "fractional_unprotected_qty": "0",
                        "position_qty": 10,
                        "orders_readable": True,
                        "resting_stop_shares": 8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _seed_ibkr(unprot=1, total_native=9)
    r_comb, u_comb = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert u_comb == pytest.approx(3.0) and r_comb == pytest.approx(17.0 / 20.0)
    _seed_ibkr()

    # True zero open positions (all_shares_protected=True) -> ratio=1.0, unprot=0.0
    (manifests / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "live_execution_enabled": False,
                "status": "SUPERVISING",
                "active_positions": [],
                "active_positions_count": 0,
            }
        ),
        encoding="utf-8",
    )
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": True,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
            }
        ),
        encoding="utf-8",
    )
    r_zero, u_zero = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert r_zero == pytest.approx(1.0) and u_zero == pytest.approx(0.0)

    # Partial coverage (10 shares, 2 unprotected) -> ratio=0.8, unprot=2.0
    _seed_ibkr()
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 10,
                "unprotected_shares_count": 2,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": False,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "whole_shares": 10,
                        "natively_protected_shares": 8,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 2,
                        "fractional_unprotected_qty": "0",
                        "position_qty": 10,
                        "orders_readable": True,
                        "resting_stop_shares": 8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_present = agg.aggregate(now_utc=now_dt)
    r_part, u_part = _collect_broker_cov(m_present)
    assert r_part == pytest.approx(0.8) and u_part == pytest.approx(2.0)

    # P1-6 strict hardening: 175s (>120s), invalid frac, hidden IBKR gap, stale movers
    cov_175 = {
        "schema_version": "tier0.lossless-coverage.v1",
        "generated_at_utc": (now_dt - timedelta(seconds=175)).isoformat(),
        "environment": "PAPER",
        "paper_only": True,
        "complete": True,
        "position_shares_total": 10,
        "unprotected_shares_count": 0,
        "fractional_unprotected_qty": 0.0,
        "all_shares_protected": True,
        "accounts_not_read": [],
        "orders_unreadable_accounts": [],
    }
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(cov_175), encoding="utf-8"
    )
    r_175, _ = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_175)

    cov_bad_frac = {
        **cov_175,
        "generated_at_utc": now_dt.isoformat(),
        "fractional_unprotected_qty": "not-a-number",
    }
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(cov_bad_frac), encoding="utf-8"
    )
    r_badf, _ = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_badf)

    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps({**cov_bad_frac, "fractional_unprotected_qty": 0.0}), encoding="utf-8"
    )
    (manifests / "ibkr_du_4002_live_automation_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "unprotected_shares_count_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "live_execution_enabled": False,
                "account_alias": "IBKR_DU_4002",
                "account_id": "DU4002",
                "unprotected_shares_count": 2,
            }
        ),
        encoding="utf-8",
    )
    r_ibkr_gap, _ = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_ibkr_gap)
    _seed_ibkr()
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 10,
                "unprotected_shares_count": 2,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": False,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "whole_shares": 10,
                        "natively_protected_shares": 8,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 2,
                        "fractional_unprotected_qty": "0",
                        "position_qty": 10,
                        "orders_readable": True,
                        "resting_stop_shares": 8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # P1-14 & P2-02: stale price_observed_at_utc rejected; newer duplicate beats older 160
    # stale momentum yields NaN ignition count (never false 0)
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "entries": [
                    {
                        "symbol": "OLDM",
                        "session": "RTH",
                        "score": 150.0,
                        "rvol": 4.0,
                        "price_observed_at_utc": (now_dt - timedelta(hours=2)).isoformat(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_stale_mom = agg.aggregate(now_utc=now_dt)
    assert m_stale_mom["tv_half_auto"]["momentum_movers"] == []
    assert m_stale_mom["tv_half_auto"]["momentum_stale"] is True
    reg_stale_mom, _ = perf.export_prometheus_metrics(m_stale_mom)
    ign_stale = [
        s.value
        for mf in reg_stale_mom.collect()
        for s in mf.samples
        if s.name == "tier0_momentum_ignition_count"
    ]
    assert len(ign_stale) == 1 and math.isnan(ign_stale[0])

    # Newer duplicate NVDA (score 20) must beat earlier older NVDA (score 160)
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "entries": [
                    {
                        "symbol": "NVDA",
                        "calibrated_category": "PREMARKET_CATALYST_LEADER",
                        "session": "RTH",
                        "score": 160.0,
                        "rvol": 4.0,
                        "price_observed_at_utc": (now_dt - timedelta(seconds=80)).isoformat(),
                    },
                    {
                        "symbol": "NVDA",
                        "calibrated_category": "PREMARKET_CATALYST_LEADER",
                        "session": "RTH",
                        "score": 20.0,
                        "rvol": 2.0,
                        "price_observed_at_utc": now_dt.isoformat(),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    m_dup_mom = agg.aggregate(now_utc=now_dt)
    assert [m["score"] for m in m_dup_mom["tv_half_auto"]["momentum_movers"]] == [20.0]
    assert m_dup_mom["tv_half_auto"]["momentum_ignition_count"] == 1
    (manifests / "live_whole_market_movers_manifest.json").unlink()

    # P1-1 symlink to LIVE lane status MUST NOT leak into paper_lanes_only_performance
    live_src = manifests / "_live_secret.json"
    live_src.write_text(
        json.dumps({"environment": "LIVE", "paper_only": False, "equity": 777.25}),
        encoding="utf-8",
    )
    sym_pa1 = manifests / "alpaca_pa1_live_automation_status.json"
    sym_pa1.symlink_to(live_src)
    agg.aggregate(now_utc=now_dt)
    proj = json.loads(
        (manifests / "paper_lanes_only_performance_manifest.json").read_text(encoding="utf-8")
    )
    assert proj["paper_only"] is False
    assert proj["provenance_verified"] is False
    assert proj["per_lane"]["ALPACA_PA1"]["equity"] is None
    assert proj["per_lane"]["ALPACA_PA1"]["status_provenance_verified"] is False
    sym_pa1.unlink()
    live_src.unlink()

    # P1-6 & P2-3 & P2-05: genuine price_observed_at_utc drives observation epoch (no gen fallback)
    obs_nvda_iso = (now_dt - timedelta(seconds=15)).isoformat()
    obs_amd_iso = (now_dt - timedelta(seconds=25)).isoformat()
    m_present["tv_half_auto"]["momentum_stale"] = False
    m_present["tv_half_auto"]["momentum_all_fresh_movers"] = None
    m_present["tv_half_auto"]["momentum_movers"] = [
        {
            "symbol": "NVDA",
            "calibrated_category": "B",
            "session": "RTH",
            "price_observed_at_utc": obs_nvda_iso,
            "score": 160.0,
            "rvol": 5.0,
        },
        {
            "symbol": "NVDA",
            "calibrated_category": "A",
            "session": "RTH",
            "price_observed_at_utc": obs_amd_iso,
            "score": 140.0,
            "rvol": 4.0,
        },
        {
            "symbol": "AMD",
            "calibrated_category": "A",
            "session": "RTH",
            "price_observed_at_utc": obs_amd_iso,
            "score": 120.0,
            "rvol": 3.0,
        },
    ]
    reg_mom, _ = perf.export_prometheus_metrics(m_present)
    score_samples = [
        (s.labels, s.value)
        for mf in reg_mom.collect()
        for s in mf.samples
        if s.name == "tier0_momentum_top_score"
    ]
    epoch_samples = [
        (s.labels, s.value)
        for mf in reg_mom.collect()
        for s in mf.samples
        if s.name == "tier0_momentum_batch_epoch_seconds"
    ]
    assert len(score_samples) == 2
    by_sym = {lbl["symbol"]: val for lbl, val in score_samples}
    assert by_sym == {"NVDA": 160.0, "AMD": 120.0}
    assert by_sym["NVDA"] > by_sym["AMD"] > 100.0
    assert len(epoch_samples) == 2
    epoch_by_sym = {lbl["symbol"]: val for lbl, val in epoch_samples}
    assert epoch_by_sym["NVDA"] == pytest.approx(
        datetime.fromisoformat(obs_nvda_iso).timestamp(), abs=1e-3
    )
    assert epoch_by_sym["AMD"] == pytest.approx(
        datetime.fromisoformat(obs_amd_iso).timestamp(), abs=1e-3
    )

    # Evaluate Panel 8 PromQL dedup + freshness semantics against OTel 5m stale-category ghost case
    eval_now = now_dt.timestamp()
    series_pool = [
        # Stale category A (score 140) cached in OTel Collector 90s ago, scraped at eval_now
        {
            "symbol": "NVDA",
            "calibrated_category": "A",
            "session": "RTH",
            "score": 140.0,
            "batch_ts": eval_now - 90.0,
        },
        # Current category B (score 20) emitted at eval_now
        {
            "symbol": "NVDA",
            "calibrated_category": "B",
            "session": "RTH",
            "score": 20.0,
            "batch_ts": eval_now,
        },
        # Stale >120s symbol (t - 20m) must be excluded completely
        {
            "symbol": "OLD",
            "calibrated_category": "A",
            "session": "RTH",
            "score": 199.0,
            "batch_ts": eval_now - 1200.0,
        },
        # Scores > 100 retained unclipped
        {
            "symbol": "AMD",
            "calibrated_category": "A",
            "session": "RTH",
            "score": 120.0,
            "batch_ts": eval_now,
        },
        {
            "symbol": "SMCI",
            "calibrated_category": "A",
            "session": "RTH",
            "score": 160.0,
            "batch_ts": eval_now,
        },
    ]
    max_ts_by_sym: dict[str, float] = {}
    for s in series_pool:
        sym = str(s["symbol"])
        max_ts_by_sym[sym] = max(max_ts_by_sym.get(sym, -1.0), float(s["batch_ts"]))
    selected = [
        s
        for s in series_pool
        if float(s["batch_ts"]) == max_ts_by_sym[str(s["symbol"])]
        and (eval_now - float(s["batch_ts"])) <= 120.0
    ]
    assert [(s["symbol"], s["calibrated_category"], s["score"]) for s in selected] == [
        ("NVDA", "B", 20.0),
        ("AMD", "A", 120.0),
        ("SMCI", "A", 160.0),
    ]
    # Verify actual Grafana dashboard JSON expressions carry structural freshness & provenance gates
    dash_path = (
        Path(__file__).resolve().parents[1]
        / "docker"
        / "grafana"
        / "dashboards"
        / "tier0-order-presets-momentum.json"
    )
    dash_panels = {
        int(p["id"]): [str(t.get("expr", "")) for t in p.get("targets", [])]
        for p in json.loads(dash_path.read_text(encoding="utf-8")).get("panels", [])
        if "id" in p
    }
    assert any(
        "tier0_paper_farm_provenance_verified) == 1" in e
        and "tier0_paper_farm_provenance_observed_epoch_seconds)) <= 120" in e
        for e in dash_panels[1]
    )
    assert any(
        "tier0_paper_farm_lane_provenance_verified == 1" in e
        and "tier0_paper_farm_lane_observed_epoch_seconds) <= 120" in e
        for e in dash_panels[6]
    )
    assert any(
        "max by (symbol)" in e
        and "calibrated_category" in e
        and "tier0_momentum_batch_epoch_seconds" in e
        and "<= 120" in e
        for e in dash_panels[8]
    )
    assert any(
        "on(symbol, session)" in e and "tier0_momentum_batch_epoch_seconds" in e and "<= 120" in e
        for e in dash_panels[9]
    )
    assert any(
        "on(symbol, session)" in e
        and "tier0_momentum_darkpool_trf_ratio" in e
        and "tier0_momentum_batch_epoch_seconds" in e
        and "tier0_momentum_observed_epoch_seconds)) <= 120" in e
        for e in dash_panels[9]
    )
    assert (
        sum(
            1 for e in dash_panels[11] if "min(tier0_paper_farm_broker_coverage_verified) == 1" in e
        )
        == 2
    )

    # Round 4 P1-01/03/04/14 & P2-03 regressions:
    # 1) P1-01: IBKR position_shares_total=10 with zero native/managed/unprot MUST fail closed
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": True,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
            }
        ),
        encoding="utf-8",
    )
    (manifests / "ibkr_du_4002_live_automation_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "unprotected_shares_count_at_utc": now_dt.isoformat(),
                "submitter_telemetry_copied": False,
                "environment": "PAPER",
                "paper_only": True,
                "live_execution_enabled": False,
                "account_alias": "IBKR_DU_4002",
                "account_id": "DUT999001",
                "ready": True,
                "tcp_reachable": True,
                "worker_active": True,
                "worker_heartbeat_utc": now_dt.isoformat(),
                "native_submitter_wired": True,
                "position_shares_total": 10,
                "native_covered_shares": 0,
                "enforceable_managed_covered_shares": 0,
                "unprotected_shares_count": 0,
            }
        ),
        encoding="utf-8",
    )
    r_inconsistent, _ = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_inconsistent)

    # 2) P1-04: empty valid exec active_positions must NOT fall through to LIVE coord_doc
    (manifests / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "live_execution_enabled": False,
                "status": "SUPERVISING",
                "active_positions": [],
            }
        ),
        encoding="utf-8",
    )
    pack_dir_r4 = manifests / "tv_sota_pack"
    pack_dir_r4.mkdir(parents=True, exist_ok=True)
    (pack_dir_r4 / "tv_engine_coordination_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "paper_only": False,
                "live_execution_enabled": True,
                "active_positions": [
                    {
                        "symbol": "SPY",
                        "account": "ALPACA_PA1",
                        "paper_only": True,
                        "live_execution_enabled": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_empty_pos = agg.aggregate(now_utc=now_dt)
    assert m_empty_pos["tv_half_auto"]["active_trailed_positions"] == []
    (pack_dir_r4 / "tv_engine_coordination_manifest.json").unlink()
    (manifests / "paper_farm_execution_status.json").unlink()

    # 3) P1-14: missing price_observed_at_utc rejects bar_close_utc; 16 fresh symbols keep counts
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "entries": [
                    {
                        "symbol": "NOOBS",
                        "calibrated_category": "PREMARKET_CATALYST_LEADER",
                        "session": "RTH",
                        "score": 180.0,
                        "rvol": 5.0,
                        "bar_close_utc": now_dt.isoformat(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_no_obs = agg.aggregate(now_utc=now_dt)
    assert m_no_obs["tv_half_auto"]["momentum_movers"] == []
    assert m_no_obs["tv_half_auto"]["momentum_stale"] is True

    entries_16 = [
        {
            "symbol": f"SYM{i:02d}",
            "calibrated_category": "PREMARKET_CATALYST_LEADER" if i == 15 else "OTHER",
            "session": "RTH",
            "score": 10.0 if i == 15 else float(100 + i),
            "rvol": 4.0,
            "price_observed_at_utc": (
                now_dt - timedelta(seconds=(1 if i == 15 else 2 + i))
            ).isoformat(),
        }
        for i in range(16)
    ]
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({"generated_at_utc": now_dt.isoformat(), "entries": entries_16}),
        encoding="utf-8",
    )
    m_16 = agg.aggregate(now_utc=now_dt)
    assert len(m_16["tv_half_auto"]["momentum_movers"]) == 15
    assert "SYM15" not in {m["symbol"] for m in m_16["tv_half_auto"]["momentum_movers"]}
    assert m_16["tv_half_auto"]["momentum_ignition_count"] == 1
    reg_16, _ = perf.export_prometheus_metrics(m_16)
    ign_16 = [
        s.value
        for mf in reg_16.collect()
        for s in mf.samples
        if s.name == "tier0_momentum_ignition_count"
    ]
    assert ign_16 == [1.0]
    (manifests / "live_whole_market_movers_manifest.json").unlink()

    # 4) P2-03 & P1-03: NULL IS -> Prom NaN / OTel omitted (never 0.0); cross-lane rejected
    null_is_db = manifests / "paper_lane_pa1.duckdb"
    with duckdb.connect(str(null_is_db)) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, symbol VARCHAR, side VARCHAR, "
            "filled_qty DOUBLE, fill_price DOUBLE, implementation_shortfall_bps DOUBLE, "
            "total_net_cost_bps DOUBLE, markout_60s_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO paper_tca_fills VALUES "
            "('ALPACA_PA1','NVDA','BUY',1,100.0,NULL,NULL,NULL),"
            "('ALPACA_PA1','AMD','BUY',1,100.0,NULL,NULL,NULL),"
            "('ALPACA_PA1','SOXL','BUY',1,50.0,NULL,NULL,NULL)"
        )
        conn.execute("CREATE TABLE paper_roundtrips (account VARCHAR, realized_pnl_usd DOUBLE)")
        conn.execute("INSERT INTO paper_roundtrips VALUES ('ALPACA_PA2', 751.25)")
    m_null_is = agg.aggregate(now_utc=now_dt)
    assert m_null_is["summary"]["tca_fills_count"] == 0  # PA2 roundtrips contamination rejected DB
    assert m_null_is["per_lane"]["ALPACA_PA1"]["realized_pnl_usd"] == 0.0
    assert m_null_is["summary"]["mean_is_bps"] is None
    with duckdb.connect(str(null_is_db)) as conn:
        conn.execute("DROP TABLE paper_roundtrips")
    m_null_is_ok = agg.aggregate(now_utc=now_dt)
    assert m_null_is_ok["summary"]["tca_fills_count"] == 3
    assert m_null_is_ok["summary"]["tca_is_sample_count"] == 0
    assert m_null_is_ok["summary"]["mean_is_bps"] is None
    reg_null_is, _ = perf.export_prometheus_metrics(m_null_is_ok)
    null_is_prom = [
        s.value
        for mf in reg_null_is.collect()
        for s in mf.samples
        if s.name == "tier0_paper_farm_combined_tca_mean_is_bps"
    ]
    assert len(null_is_prom) == 1 and math.isnan(null_is_prom[0])
    tel_null = perf.record_paper_farm_telemetry(m_null_is_ok)
    assert "tier0.paper_farm.combined_tca_mean_is_bps" not in set(tel_null["otel_metric_names"])
    null_is_db.unlink()

    # Round 5 regressions (P1-01/09/10/11/17):
    # a) P1-01: empty share_protection_table with shares>0 & orders_readable=False/zero stops fail
    _seed_ibkr()
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 5,
                "natively_protected_shares": 5,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": True,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [],
            }
        ),
        encoding="utf-8",
    )
    r_empty_tbl, u_empty_tbl = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_empty_tbl) and math.isnan(u_empty_tbl)

    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "generated_at_utc": now_dt.isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "complete": True,
                "position_shares_total": 5,
                "natively_protected_shares": 5,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0.0,
                "all_shares_protected": True,
                "accounts_not_read": [],
                "orders_unreadable_accounts": [],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "side": "LONG",
                        "environment": "PAPER",
                        "paper_only": True,
                        "whole_shares": 5,
                        "natively_protected_shares": 5,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "fractional_unprotected_qty": "0",
                        "orders_readable": False,
                        "resting_stop_shares": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_unreadable, u_unreadable = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert math.isnan(r_unreadable) and math.isnan(u_unreadable)
    (manifests / "lossless_coverage_manifest.json").unlink()

    # b) P1-09: account_id='PA2', lane_id='IBKR', paper_only='false', NULL id, cross-lane
    pa1_iso_db = manifests / "paper_lane_pa1.duckdb"
    for bad_sql in (
        "INSERT INTO paper_tca_fills VALUES "
        "('ALPACA_PA1','PA2','L1','TRUE','NVDA','BUY',1,100.0,1.0,1.0,2.0)",
        "INSERT INTO paper_tca_fills VALUES "
        "('ALPACA_PA1','PA1','IBKR','TRUE','NVDA','BUY',1,100.0,1.0,1.0,2.0)",
        "INSERT INTO paper_tca_fills VALUES "
        "('ALPACA_PA1','PA1','L1','false','NVDA','BUY',1,100.0,1.0,1.0,2.0)",
        "INSERT INTO paper_tca_fills VALUES "
        "(NULL,NULL,NULL,'TRUE','NVDA','BUY',1,100.0,1.0,1.0,2.0)",
    ):
        with duckdb.connect(str(pa1_iso_db)) as conn:
            conn.execute("DROP TABLE IF EXISTS paper_tca_fills")
            conn.execute(
                "CREATE TABLE paper_tca_fills ("
                "account VARCHAR, account_id VARCHAR, lane_id VARCHAR, "
                "paper_only VARCHAR, symbol VARCHAR, side VARCHAR, filled_qty DOUBLE, "
                "fill_price DOUBLE, implementation_shortfall_bps DOUBLE, "
                "total_net_cost_bps DOUBLE, markout_60s_bps DOUBLE)"
            )
            conn.execute(bad_sql)
        assert agg.aggregate(now_utc=now_dt)["summary"]["tca_fills_count"] == 0, bad_sql
    pa1_status_p = manifests / "alpaca_pa1_live_automation_status.json"
    orig_pa1_bytes = pa1_status_p.read_text(encoding="utf-8") if pa1_status_p.exists() else None
    pa1_status_p.write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
                "environment": "PAPER",
                "account_alias": "ALPACA_PA1",
                "account_id": "PA1",
                "lane_id": "L1_ORB_BURST",
                "equity": 100000.0,
            }
        ),
        encoding="utf-8",
    )
    pa1_iso_db.unlink(missing_ok=True)
    with duckdb.connect(str(pa1_iso_db)) as conn:
        conn.execute("CREATE TABLE paper_activity_cursor (account VARCHAR, updated_at_utc VARCHAR)")
        conn.execute(
            "INSERT INTO paper_activity_cursor VALUES ('ALPACA_PA1', ?)",
            [now_dt.isoformat()],
        )
    clean_pa1_lane = agg.aggregate(now_utc=now_dt)["per_lane"]["ALPACA_PA1"]
    assert clean_pa1_lane["status_provenance_verified"] is True
    assert clean_pa1_lane["activity_cursor_updated_at_utc"] == now_dt.isoformat()
    with duckdb.connect(str(pa1_iso_db)) as conn:
        conn.execute("DELETE FROM paper_activity_cursor")
        conn.execute(
            "INSERT INTO paper_activity_cursor VALUES ('ALPACA_PA2', ?)",
            [now_dt.isoformat()],
        )
    assert (
        agg.aggregate(now_utc=now_dt)["per_lane"]["ALPACA_PA1"]["activity_cursor_updated_at_utc"]
        is None
    )
    pa1_iso_db.unlink()

    # c) P1-10: PermissionError from lstat raises _UnsafeDuckDBError fail-closed
    with pytest.MonkeyPatch.context() as mp_sc:
        mp_sc.setattr(
            Path,
            "lstat",
            lambda _self: (_ for _ in ()).throw(PermissionError("denied")),
        )
        with pytest.raises(perf._UnsafeDuckDBError):
            perf._sidecar_snapshot_state(manifests / "missing.duckdb")

    # d) P1-13 & P1-17: same-session sweep_records supplies ts; cross-session & bar_close fail
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "entries": [
                    {"symbol": "NVDA", "session": "RTH", "score": 115.0, "rvol": 3.5},
                    {"symbol": "MSFT", "session": "PRE_MARKET", "score": 120.0, "rvol": 3.0},
                ],
                "sweep_records": [
                    {
                        "symbol": "NVDA",
                        "session": "RTH",
                        "price_observed_at_utc": (now_dt - timedelta(seconds=5)).isoformat(),
                    },
                    {
                        "symbol": "MSFT",
                        "session": "RTH",
                        "price_observed_at_utc": (now_dt - timedelta(seconds=5)).isoformat(),
                    },
                ],
                "top_movers": [
                    {
                        "symbol": "AMD",
                        "session": "RTH",
                        "score": 110.0,
                        "bar_close_utc": now_dt.isoformat(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_swp = agg.aggregate(now_utc=now_dt)["tv_half_auto"]["momentum_movers"]
    assert [m["symbol"] for m in m_swp] == ["NVDA"]
    (manifests / "live_whole_market_movers_manifest.json").unlink()

    # Round 6 regressions (P1-01/02/03/04/05/06/08/13 & P2-03):
    _seed_ibkr()
    cov_125 = {
        "schema_version": "tier0.lossless-coverage.v1",
        "generated_at_utc": now_dt.isoformat(),
        "environment": "PAPER",
        "paper_only": True,
        "complete": True,
        "position_shares_total": 1,
        "unprotected_shares_count": 0,
        "fractional_unprotected_qty": "0",
        "all_shares_protected": True,
        "accounts_not_read": [],
        "orders_unreadable_accounts": [],
        "share_protection_table": [
            {
                "account": "ALPACA_PA1",
                "symbol": "NVDA",
                "whole_shares": 1,
                "natively_protected_shares": 1,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": "0",
                "position_qty": "1.25",
                "orders_readable": True,
                "resting_stop_shares": 1,
            }
        ],
    }
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(cov_125), encoding="utf-8"
    )
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])

    cov_feed = json.loads(json.dumps(cov_125))
    cov_feed["share_protection_table"][0]["position_qty"] = "1"
    cov_feed["share_protection_table"][0]["guard_heartbeat_age_secs"] = 900
    cov_feed["share_protection_table"][0]["feed_status"] = "FEED_DOWN"
    (manifests / "lossless_coverage_manifest.json").write_text(
        json.dumps(cov_feed), encoding="utf-8"
    )
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])

    # 1e-400 fractional gap & duplicate key fail closed (P1-02)
    (manifests / "lossless_coverage_manifest.json").write_text(
        '{"schema_version":"tier0.lossless-coverage.v1","generated_at_utc":"'
        + now_dt.isoformat()
        + '","environment":"PAPER","paper_only":true,"paper_only":false,"complete":true,'
        '"position_shares_total":0,"unprotected_shares_count":0,"all_shares_protected":true,'
        '"accounts_not_read":[],"orders_unreadable_accounts":[],"share_protection_table":[]}',
        encoding="utf-8",
    )
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])

    (manifests / "lossless_coverage_manifest.json").write_text(
        '{"schema_version":"tier0.lossless-coverage.v1","generated_at_utc":"'
        + now_dt.isoformat()
        + '","environment":"PAPER","paper_only":true,"complete":true,'
        '"position_shares_total":0,"unprotected_shares_count":0,'
        '"fractional_unprotected_qty":1e-400,"all_shares_protected":true,'
        '"accounts_not_read":[],"orders_unreadable_accounts":[],"share_protection_table":[]}',
        encoding="utf-8",
    )
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])
    (manifests / "lossless_coverage_manifest.json").unlink()

    pa1_status_p.write_text(
        json.dumps(
            {
                "generated_at_utc": now_dt.isoformat(),
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
                "environment": "PAPER",
                "account_alias": "ALPACA_PA1",
                "account_id": "PA2",
                "lane_id": "L2_STRUCTURAL_TREND",
                "equity": 100000.0,
            }
        ),
        encoding="utf-8",
    )
    assert (
        agg.aggregate(now_utc=now_dt)["per_lane"]["ALPACA_PA1"]["status_provenance_verified"]
        is False
    )
    with duckdb.connect(str(pa1_iso_db)) as conn:
        conn.execute(
            "CREATE TABLE paper_daily_fuse (account VARCHAR, day VARCHAR, tripped BOOLEAN)"
        )
        conn.execute(
            "INSERT INTO paper_daily_fuse VALUES ('ALPACA_PA2', ?, TRUE)",
            [now_dt.date().isoformat()],
        )
    assert agg.aggregate(now_utc=now_dt)["per_lane"]["ALPACA_PA1"]["breaker_latched"] is False
    pa1_iso_db.unlink()
    if orig_pa1_bytes is None:
        pa1_status_p.unlink(missing_ok=True)
    else:
        pa1_status_p.write_text(orig_pa1_bytes, encoding="utf-8")

    # Round 8 P1-04/05/06/07/10/11 & P2-01/02 regressions:
    _seed_ibkr()
    cov_ok_base = {
        "schema_version": "tier0.lossless-coverage.v1",
        "generated_at_utc": now_dt.isoformat(),
        "environment": "PAPER",
        "paper_only": True,
        "complete": True,
        "position_shares_total": 10,
        "unprotected_shares_count": 2,
        "fractional_unprotected_qty": "0",
        "all_shares_protected": False,
        "accounts_not_read": [],
        "orders_unreadable_accounts": [],
        "share_protection_table": [
            {
                "account": "ALPACA_PA1",
                "account_id": "PA1",
                "symbol": "NVDA",
                "whole_shares": 10,
                "natively_protected_shares": 8,
                "synthetically_supervised_shares": 0,
                "unprotected_shares_count": 2,
                "fractional_unprotected_qty": "0",
                "position_qty": "10",
                "unprotected_reason": "NO_STOP",
                "mode": "NATIVE_PARTIAL",
                "orders_readable": True,
                "resting_stop_shares": 8,
            }
        ],
    }
    # P2-02: producer-style NATIVE_PARTIAL with unprotected_reason still reports 0.8 & 2 uncovered
    (manifests / "lossless_coverage_manifest.json").write_text(json.dumps(cov_ok_base), "utf-8")
    r_np, u_np = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert r_np == pytest.approx(0.8) and u_np == pytest.approx(2.0)
    # P1-04: Alpaca row wrong account_id -> NaN
    cov_bad_aid = json.loads(json.dumps(cov_ok_base))
    cov_bad_aid["share_protection_table"][0]["account_id"] = "ALPACA_PA2"
    (manifests / "lossless_coverage_manifest.json").write_text(json.dumps(cov_bad_aid), "utf-8")
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])
    # P1-06: Missing execution status -> NaN
    (manifests / "lossless_coverage_manifest.json").write_text(json.dumps(cov_ok_base), "utf-8")
    (manifests / "paper_farm_execution_status.json").unlink()
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])
    # P1-07: IBKR fractional_unprotected_qty=0.25 propagates to uncovered count
    _seed_ibkr()
    ibkr_f = json.loads((manifests / "ibkr_du_4002_live_automation_status.json").read_text("utf-8"))
    ibkr_f["fractional_unprotected_qty"] = "0.25"
    (manifests / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_f), "utf-8")
    r_if, u_if = _collect_broker_cov(agg.aggregate(now_utc=now_dt))
    assert u_if == pytest.approx(2.25) and r_if < 1.0
    # P1-04 & P1-05: IBKR port 4001 and missing synthetic_supervisor_heartbeat_utc -> NaN
    ibkr_f["fractional_unprotected_qty"] = "0"
    ibkr_f["port"] = 4001
    (manifests / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_f), "utf-8")
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])
    ibkr_f.pop("port")
    ibkr_f.update(
        enforceable_managed_covered_shares=5,
        synthetic_supervisor_armed=True,
        synthetic_exit_route_verified=True,
        synthetic_supervisor_heartbeat_utc=None,
    )
    (manifests / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_f), "utf-8")
    assert math.isnan(_collect_broker_cov(agg.aggregate(now_utc=now_dt))[0])
    # P1-10: 1h-old DEAD execution doc suppresses active trailing positions & gauges
    (manifests / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": (now_dt - timedelta(hours=1)).isoformat(),
                "environment": "PAPER",
                "paper_only": True,
                "live_execution_enabled": False,
                "status": "DEAD",
                "active_trailed_positions_count": 1,
                "active_positions": [
                    {
                        "symbol": "NVDA",
                        "account": "ALPACA_PA1",
                        "lock_tier": 3,
                        "fast_sell_armed": True,
                    }
                ],
            }
        ),
        "utf-8",
    )
    m_dead = agg.aggregate(now_utc=now_dt)
    assert m_dead["tv_half_auto"]["active_trailed_positions"] == []
    reg_dead, _ = perf.export_prometheus_metrics(m_dead, now_utc=now_dt)
    dead_samples = [
        (s.name, s.value)
        for mf in reg_dead.collect()
        for s in mf.samples
        if s.name
        in {"tier0_paper_farm_active_trailed_positions", "tier0_position_profit_lock_tier"}
    ]
    assert all(name != "tier0_position_profit_lock_tier" for name, _ in dead_samples)
    assert any(
        name == "tier0_paper_farm_active_trailed_positions" and math.isnan(val)
        for name, val in dead_samples
    )
    # P1-11: No identity column and synthetic IBKR-live account_id fail DuckDB clean check
    with duckdb.connect(str(pa1_iso_db)) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills "
            "(symbol VARCHAR, side VARCHAR, implementation_shortfall_bps DOUBLE)"
        )
        conn.execute("INSERT INTO paper_tca_fills VALUES ('NVDA', 'BUY', 1.0)")
    assert agg.aggregate(now_utc=now_dt)["summary"]["tca_fills_count"] == 0
    pa1_iso_db.unlink()
    live_acct_stub = "U" + "999" + "0001"
    with duckdb.connect(str(pa1_iso_db)) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills (account VARCHAR, account_id VARCHAR, "
            "symbol VARCHAR, side VARCHAR, implementation_shortfall_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?)",
            ["ALPACA_PA1", live_acct_stub, "NVDA", "BUY", 1.0],
        )
    assert agg.aggregate(now_utc=now_dt)["summary"]["tca_fills_count"] == 0
    pa1_iso_db.unlink()
    (manifests / "lossless_coverage_manifest.json").unlink(missing_ok=True)
    (manifests / "paper_farm_execution_status.json").unlink(missing_ok=True)

    sc_test = manifests / "sc_gen_test.duckdb"
    sc_wal = manifests / "sc_gen_test.duckdb.wal"
    sc_test.write_bytes(b"db")
    sc_wal.write_bytes(b"w1")
    g_a = perf._sidecar_snapshot_state(sc_test)
    import os as _os_ut

    _os_ut.utime(sc_wal, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    g_b = perf._sidecar_snapshot_state(sc_test)
    assert g_a != g_b
    sc_test.unlink()
    sc_wal.unlink()
    assert perf._read_duckdb_counts(manifests / "disappearing.duckdb")["ledger_read_ok"] is False
    assert (
        perf._doc_contains_forbidden_live_tokens(
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "order_eligible": False,
                "venue_order_handles": {
                    "ALPACA_LIVE_PRO_LINE_1000": {
                        "executable_now": False,
                        "live_execution_enabled": False,
                        "paper_only": False,
                        "environment": "LIVE",
                        "nested": {"live_execution_enabled": True},
                    }
                },
            }
        )
        is True
    )
