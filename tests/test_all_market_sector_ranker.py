"""Unit and contract tests for All-Market 5-Pillar & 11-GICS Sector Rotation Ranker (Wave 21).

Verifies:
- Deterministic SEC 4-digit SIC -> 11 GICS mapping, subtheme ETF tags, direct ETF recognition,
  strict ASCII SIC validation, explicit is_etf preservation, and explicit UNMAPPED retention.
- Exact numerical + rank parity (< 1e-9, half_away_from_zero) between vectorized Polars and
  DuckDB SQL engines across all 5 pillars on a 2,000-symbol cohort with zero truncation.
- Fractional NATR normalization (0.02 -> 2.0%, 6% move -> 3.0 sigma) & scanner historical edge
  vocabulary (PROVEN_POSITIVE_EDGE / MIXED_POSITIVE_WINRATE / NEGATIVE_PREWALL_EDGE).
- Locked H128 ANTI_CHASE_MEAN_REVERSION monotonicity (including 11.99% vs 12.00% boundary).
- Full 11-GICS Sector Rotation Board emission (LIVE_COHORT / NO_ACTIVE_MOVERS) + UNMAPPED.
- Rejection of legacy manifest unions and preservation of full pre-slice capture.
- FINOS symbol projection, kiosk URL, and immutable risk.py SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import polars as pl
import pytest
import yaml
from alpaca.data.enums import DataFeed
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tier0_sota.live import all_market_sector_ranker as ranker
from tier0_sota.live import performance as perf
from tier0_sota.live.scanner import ExtremeMoverScanner
from tier0_sota.openbb_backend import main as openbb_main

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def test_sic_to_11_gics_subthemes_direct_etfs_and_unmapped_retained() -> None:
    expected_samples = [
        ("NVDA", "3674", "XLK", "SOXX"),
        ("AMAT", "3559", "XLK", "SOXX"),
        ("MSFT", "7372", "XLK", ""),
        ("JPM", "6021", "XLF", "KRE"),
        ("XOM", "1311", "XLE", ""),
        ("MRNA", "2836", "XLV", "IBB"),
        ("UNH", "6324", "XLV", ""),
        ("BA", "3721", "XLI", ""),
        ("WM", "4953", "XLI", ""),
        ("TSLA", "3711", "XLY", ""),
        ("AMZN", "5961", "XLY", ""),
        ("KO", "2086", "XLP", ""),
        ("WMT", "5331", "XLP", ""),
        ("NEE", "4911", "XLU", ""),
        ("NEM", "1040", "XLB", ""),
        ("PLD", "6798", "XLRE", ""),
        ("VZ", "4813", "XLC", ""),
        ("NFLX", "7841", "XLC", ""),
    ]
    seen_sectors: set[str] = set()
    for sym, sic, exp_sector, exp_subtheme in expected_samples:
        meta = ranker.classify_symbol_sector(sym, raw_sic=sic)
        assert meta["sector_code"] == exp_sector, (sym, sic, meta)
        assert meta["subtheme_etf"] == exp_subtheme, (sym, sic, meta)
        assert meta["is_etf"] is False
        assert meta["sector_mapping_source"] == "SEC_SIC"
        seen_sectors.add(meta["sector_code"])
    assert seen_sectors == ranker.GICS_SECTOR_CODES

    # Small-cap fallback IWM subtheme
    small_meta = ranker.classify_symbol_sector(
        "SMCP", raw_sic="7372", price_tier="SMALLCAP_EARLY_1_TO_10"
    )
    assert small_meta["sector_code"] == "XLK"
    assert small_meta["subtheme_etf"] == "IWM"

    # Explicit is_etf=True preserved for custom ETFs outside DIRECT_ETF_MAP
    custom_etf = ranker.prepare_canonical_input_frame(
        [{"symbol": "CUSTOMETF", "sic": "3674", "is_etf": True, "daily_change_pct": 2.0}]
    )
    assert custom_etf["is_etf"].to_list() == [True]

    # Direct ETF recognition
    for etf in (
        "XLK",
        "XLF",
        "XLE",
        "XLV",
        "XLI",
        "XLY",
        "XLP",
        "XLU",
        "XLB",
        "XLRE",
        "XLC",
        "SPY",
        "QQQ",
        "IWM",
        "SOXX",
        "IBB",
        "XBI",
        "KRE",
        "RSP",
        "VIXY",
    ):
        emeta = ranker.classify_symbol_sector(etf)
        assert emeta["is_etf"] is True, etf
        assert emeta["sector_mapping_source"] == "DIRECT_ETF", etf

    # Malformed / non-ASCII / negative / out-of-range SICs map to UNMAPPED without raising
    for bad_sic in (None, "", "9999", "0000", "12345", "ABCD", "-3674", "36x74", "²345", 3674.5):
        umeta = ranker.classify_symbol_sector("MYSTERY", raw_sic=bad_sic)
        assert umeta["sector_code"] == ranker.UNMAPPED_SECTOR_CODE, bad_sic
        assert umeta["sector_mapping_source"] == "UNMAPPED", bad_sic

    # Fractional NATR normalization (repo standard 0.02 = 2.0% -> 6.0% / 2.0% = 3.0 sigma)
    natr_df = ranker.compute_all_market_5pillar_polars(
        [
            {"symbol": "FRAC", "sic": "3674", "daily_change_pct": 6.0, "natr_pct": 0.02},
            {"symbol": "LOWF", "sic": "3674", "daily_change_pct": 2.0, "natr_pct": 0.001},
            {
                "symbol": "EDGE_POS",
                "sic": "3674",
                "daily_change_pct": 4.0,
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            },
            {
                "symbol": "EDGE_NEG",
                "sic": "3674",
                "daily_change_pct": 4.0,
                "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
            },
        ]
    )
    by_sym = {r["symbol"]: r for r in natr_df.to_dicts()}
    assert by_sym["FRAC"]["natr_pct"] == pytest.approx(2.0)
    assert by_sym["FRAC"]["sigma_breakout"] == pytest.approx(3.0)
    assert by_sym["LOWF"]["sigma_breakout"] == pytest.approx(2.0 / 0.25)
    assert (
        by_sym["EDGE_POS"]["p5_catalyst_quality_score"]
        > by_sym["EDGE_NEG"]["p5_catalyst_quality_score"]
    )


def test_polars_duckdb_exact_parity_and_zero_truncation_2000_symbols() -> None:
    sics = [
        "3674",
        "7372",
        "6021",
        "1311",
        "2836",
        "3721",
        "3711",
        "2086",
        "4911",
        "1040",
        "6798",
        "4813",
        "9999",
        "",
    ]
    rows: list[dict[str, Any]] = []
    for i in range(2000):
        sym = f"SYM{i:04d}" if i >= 6 else ["XLK", "SPY", "SOXX", "IBB", "KRE", "IWM"][i]
        rows.append(
            {
                "symbol": sym,
                "sic": sics[i % len(sics)],
                "last_price": 2.5 + (i % 180),
                "daily_change_pct": ((i % 43) - 19) * 0.85,
                "intraday_from_open_pct": ((i % 17) - 8) * 0.55,
                "tod_rvol": 0.4 + (i % 33) * 0.75,
                "dollar_vol": 600_000.0 * (1 + (i % 45)),
                "spread_bps": None if i % 9 == 0 else 3.0 + (i % 85),
                "vol_buildup_ratio": 0.7 + (i % 6) * 0.35,
                "hidden_volume_ratio": (i % 10) * 0.08,
                "darkpool_trf_ratio": (i % 8) * 0.09,
                "natr_pct": 0.001 + (i % 11) * 0.005,
                "vwap_dist_pct": ((i % 15) - 7) * 0.65,
                "avwap_dist_pct": ((i % 13) - 6) * 0.55,
                "mtf_aligned_intervals": i % 6,
                "wick_rejection_ratio": (i % 10) * 0.09,
                "catalyst_score": float(i % 101),
                "confidence_score": float(i % 97),
                "disarm_count": i % 4,
                "historical_edge_tier": [
                    "PROVEN_POSITIVE_EDGE",
                    "MIXED_POSITIVE_WINRATE",
                    "NEGATIVE_PREWALL_EDGE",
                    "NEUTRAL_PREWALL_EDGE",
                ][i % 4],
                "low_rvol_demoted": (i % 17 == 0),
            }
        )

    p_df = ranker.compute_all_market_5pillar_polars(rows)
    d_df = ranker.compute_all_market_5pillar_duckdb(rows)

    # Zero truncation: all 2,000 symbols survive
    assert p_df.height == 2000
    assert d_df.height == 2000

    # Strict numerical + rank parity < 1e-9
    max_diff = ranker.compute_polars_duckdb_max_abs_diff(p_df, d_df)
    assert max_diff < 1e-9, f"Polars vs DuckDB max_diff={max_diff}"
    assert p_df["symbol"].to_list() == d_df["symbol"].to_list()
    assert p_df["market_rank"].to_list() == d_df["market_rank"].to_list()
    assert p_df["sector_rank"].to_list() == d_df["sector_rank"].to_list()
    assert p_df["h128_anti_chase_band"].to_list() == d_df["h128_anti_chase_band"].to_list()
    assert all(v is False for v in p_df["order_eligible"].to_list())
    assert all(v is False for v in d_df["order_eligible"].to_list())

    # Halfway rounding & breadth arithmetic regressions (Round 1 P1-2, Round 2 P1-1, Round 3 P1-1)
    for tie_rows in (
        [
            {"symbol": "A", "catalyst_score": 40.00000019},
            {"symbol": "B", "catalyst_score": 40.00000020},
        ],
        [
            {"symbol": "A", "catalyst_score": 1.9997999},
            {"symbol": "B", "catalyst_score": 1.9998},
        ],
        [
            {"symbol": "A", "catalyst_score": 0.690021},
            {"symbol": "B", "catalyst_score": 0.6900222222222},
            *[{"symbol": f"X{i}", "daily_chg_pct": 1.0} for i in range(4)],
        ],
    ):
        tp = ranker.compute_all_market_5pillar_polars(tie_rows)
        td = ranker.compute_all_market_5pillar_duckdb(tie_rows)
        assert tp["symbol"].to_list() == td["symbol"].to_list()
        assert ranker.compute_polars_duckdb_max_abs_diff(tp, td) < 1e-9

    # Measured NATR & AVWAP merge priority + vwap_dist_natr * natr_pct unit conversion (P1-2, P2-3)
    merged_df = ranker.compute_all_market_5pillar_polars(
        [
            {"symbol": "RETO", "sic": "3674", "daily_change_pct": 6.0, "vwap_dist_pct": 4.17},
            {
                "symbol": "RETO",
                "sic": "3674",
                "daily_change_pct": 6.0,
                "natr_pct": 0.02,
                "avwap_dist_pct": 5.963,
                "is_true_anchored_vwap": True,
            },
            {
                "symbol": "NATRVW",
                "sic": "3674",
                "daily_change_pct": 6.0,
                "natr_pct": 0.02,
                "reversal_convergence": {"vwap_dist_natr": 3.0},
            },
        ]
    )
    m_by_sym = {r["symbol"]: r for r in merged_df.to_dicts()}
    assert m_by_sym["RETO"]["natr_pct"] == pytest.approx(2.0)
    assert m_by_sym["RETO"]["sigma_breakout"] == pytest.approx(3.0)
    assert m_by_sym["RETO"]["avwap_dist_pct"] == pytest.approx(5.963)
    assert m_by_sym["NATRVW"]["vwap_dist_pct"] == pytest.approx(6.0)

    # Duplicate-symbol post-merge subtheme & round-trip stability regressions (Round 4 P1)
    for dup_rows, expected_sub in (
        ([{"symbol": "ABC"}, {"symbol": "ABC", "last_price": 5.0}], "IWM"),
        ([{"symbol": "ABC", "sector_code": "XLK"}, {"symbol": "ABC", "sic": "3674"}], "SOXX"),
    ):
        dup_p = ranker.compute_all_market_5pillar_polars(dup_rows)
        dup_rt = ranker.compute_all_market_5pillar_polars(dup_p)
        assert dup_p["subtheme_etf"].to_list() == [expected_sub]
        assert ranker.compute_polars_duckdb_max_abs_diff(dup_p, dup_rt) == 0.0

    # Ranked schema mismatches (dtype, extra column, reversed column order) rejected (empty & full)
    for bad_frame in (
        tp.with_columns(pl.col("is_etf").cast(pl.Int64)),
        tp.with_columns(pl.lit(True).alias("unexpected")),
        tp.select(tp.columns[::-1]),
        tp.clear().with_columns(pl.col("is_etf").cast(pl.Int64)),
        tp.clear().with_columns(pl.lit(True).alias("unexpected")),
        tp.clear().select(tp.columns[::-1]),
    ):
        assert math.isinf(ranker.compute_polars_duckdb_max_abs_diff(bad_frame, td))
        assert ranker._is_valid_ranked_parquet(bad_frame) is False

    # Strict parity detector rejects NaN, rank divergence, and matching nulls (P2-2, P2-4)
    nan_df = tp.with_columns(pl.lit(float("nan")).alias("p1_velocity_score"))
    assert math.isinf(ranker.compute_polars_duckdb_max_abs_diff(nan_df, td))
    flipped_df = td.reverse()
    assert math.isinf(ranker.compute_polars_duckdb_max_abs_diff(tp, flipped_df))
    null_rank_df = tp.with_columns(pl.lit(None, dtype=pl.Int64).alias("market_rank"))
    assert math.isinf(ranker.compute_polars_duckdb_max_abs_diff(null_rank_df, null_rank_df))
    null_cnt_df = tp.with_columns(pl.lit(None, dtype=pl.Int64).alias("sector_member_count"))
    assert math.isinf(ranker.compute_polars_duckdb_max_abs_diff(null_cnt_df, td))
    unequal_natr_df = tp.with_columns((pl.col("natr_pct") + 1.0).alias("natr_pct"))
    assert ranker.compute_polars_duckdb_max_abs_diff(unequal_natr_df, td) >= 1.0
    null_natr_df = tp.with_columns(pl.lit(None, dtype=pl.Float64).alias("natr_pct"))
    assert math.isinf(ranker.compute_polars_duckdb_max_abs_diff(null_natr_df, td))

    # Validate representative rows against frozen Pydantic v2 models (P2-5)
    frozen_field = "order_eligible"
    for rec in p_df.head(10).to_dicts():
        validated = ranker.AllMarket5PillarRow.model_validate(rec)
        assert validated.order_eligible is False
        with pytest.raises(ValidationError):
            setattr(validated, frozen_field, True)

    board = ranker.build_sector_rotation_board(p_df)
    assert board.height == 12  # 11 GICS + UNMAPPED
    for rec in board.to_dicts():
        s_validated = ranker.SectorRotationRow.model_validate(rec)
        assert s_validated.order_eligible is False
        with pytest.raises(ValidationError):
            setattr(s_validated, frozen_field, True)


def test_h128_anti_chase_invariant_never_boosts_composite() -> None:
    common = {
        "sic": "3674",
        "last_price": 85.0,
        "intraday_from_open_pct": 5.0,
        "tod_rvol": 6.5,
        "dollar_vol": 95_000_000.0,
        "spread_bps": 6.0,
        "vol_buildup_ratio": 2.4,
        "hidden_volume_ratio": 0.45,
        "darkpool_trf_ratio": 0.40,
        "natr_pct": 0.03,
        "vwap_dist_pct": 1.2,
        "avwap_dist_pct": 0.8,
        "mtf_aligned_intervals": 5,
        "wick_rejection_ratio": 0.75,
        "catalyst_score": 80.0,
        "confidence_score": 88.0,
        "disarm_count": 0,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "price_tier": "LARGE_CAP_LIQUID",
    }
    rows = [
        {"symbol": "PEER1", **common, "daily_change_pct": 1.5},
        {"symbol": "PEER2", **common, "daily_change_pct": 2.5},
        {"symbol": "CLEAN_MOM", **common, "daily_change_pct": 9.5},
        {"symbol": "EXT_EDGE", **common, "daily_change_pct": 12.0},
        {"symbol": "EXT_PARABOLIC", **common, "daily_change_pct": 32.0},
        {
            "symbol": "SHORT_CLEAN",
            **common,
            "daily_change_pct": -9.5,
            "intraday_from_open_pct": -5.0,
            "vwap_dist_pct": -1.2,
        },
        {
            "symbol": "SHORT_EXT",
            **common,
            "daily_change_pct": -32.0,
            "intraday_from_open_pct": -5.0,
            "vwap_dist_pct": -1.2,
        },
    ]
    for compute_fn in (
        ranker.compute_all_market_5pillar_polars,
        ranker.compute_all_market_5pillar_duckdb,
    ):
        df = compute_fn(rows)
        by_sym = {r["symbol"]: r for r in df.to_dicts()}
        assert by_sym["CLEAN_MOM"]["h128_anti_chase_band"] == "ELEVATED_MOMENTUM"
        assert by_sym["EXT_EDGE"]["h128_anti_chase_band"] == "EXTENDED_FADE_RISK"
        assert by_sym["EXT_PARABOLIC"]["h128_anti_chase_band"] == "EXTENDED_FADE_RISK"
        assert by_sym["SHORT_EXT"]["h128_anti_chase_band"] == "EXTENDED_FADE_RISK"

        # Locked H128 invariant: EXTENDED_FADE_RISK MUST NEVER boost velocity or composite
        assert by_sym["EXT_EDGE"]["p1_velocity_score"] < by_sym["CLEAN_MOM"]["p1_velocity_score"]
        assert (
            by_sym["EXT_PARABOLIC"]["p1_velocity_score"] < by_sym["EXT_EDGE"]["p1_velocity_score"]
        )
        assert (
            by_sym["EXT_EDGE"]["composite_5pillar_score"]
            < by_sym["CLEAN_MOM"]["composite_5pillar_score"]
        )
        assert (
            by_sym["EXT_PARABOLIC"]["composite_5pillar_score"]
            < by_sym["EXT_EDGE"]["composite_5pillar_score"]
        )
        assert by_sym["EXT_EDGE"]["composite_5pillar_score"] <= ranker.H128_COMPOSITE_CAP
        assert (
            by_sym["SHORT_EXT"]["composite_5pillar_score"]
            < by_sym["SHORT_CLEAN"]["composite_5pillar_score"]
        )

        # Boundary counterexample regression (P1-1): 11.99% vs 12.00% (both + and -)
        for sign in (1.0, -1.0):
            boundary_df = compute_fn(
                [
                    {"symbol": "BELOW", "sic": "3674", "daily_change_pct": sign * 11.99},
                    {"symbol": "AT_EXT", "sic": "3674", "daily_change_pct": sign * 12.00},
                ]
            )
            bmap = {r["symbol"]: r for r in boundary_df.to_dicts()}
            assert bmap["AT_EXT"]["h128_anti_chase_band"] == "EXTENDED_FADE_RISK"
            assert (
                bmap["AT_EXT"]["composite_5pillar_score"] < bmap["BELOW"]["composite_5pillar_score"]
            )


def test_sector_rotation_board_always_emits_all_11_gics_and_optional_unmapped() -> None:
    empty_board = ranker.build_sector_rotation_board(ranker.compute_all_market_5pillar_polars([]))
    assert empty_board.height == 11
    assert set(empty_board["sector_code"].to_list()) == ranker.GICS_SECTOR_CODES
    assert set(empty_board["coverage_status"].to_list()) == {"NO_ACTIVE_MOVERS"}
    assert all(v == 0.0 for v in empty_board["breadth_delta_from_50"].to_list())
    assert all(v is False for v in empty_board["order_eligible"].to_list())

    sparse_df = ranker.compute_all_market_5pillar_polars(
        [
            {
                "symbol": "NVDA",
                "sic": "3674",
                "daily_change_pct": 6.5,
                "tod_rvol": 4.2,
                "dollar_vol": 2e8,
            },
            {
                "symbol": "XOM",
                "sic": "1311",
                "daily_change_pct": -3.1,
                "tod_rvol": 2.1,
                "dollar_vol": 8e7,
            },
        ]
    )
    sparse_board = ranker.build_sector_rotation_board(sparse_df)
    assert sparse_board.height == 11
    assert sparse_board["sector_composite_rank"].to_list() == list(range(1, 12))
    live_rows = sparse_board.filter(pl.col("coverage_status") == "LIVE_COHORT")
    assert set(live_rows["sector_code"].to_list()) == {"XLK", "XLE"}

    with_unmapped_df = ranker.compute_all_market_5pillar_polars(
        [
            {
                "symbol": "NVDA",
                "sic": "3674",
                "daily_change_pct": 6.5,
                "tod_rvol": 4.2,
                "dollar_vol": 2e8,
            },
            {
                "symbol": "MYST",
                "sic": "",
                "daily_change_pct": 4.0,
                "tod_rvol": 3.0,
                "dollar_vol": 5e6,
            },
        ]
    )
    u_board = ranker.build_sector_rotation_board(with_unmapped_df)
    assert u_board.height == 12
    u_row = u_board.filter(pl.col("sector_code") == ranker.UNMAPPED_SECTOR_CODE).row(0, named=True)
    assert u_row["sector_composite_rank"] == 12
    assert u_row["active_movers_count"] == 1
    assert u_row["order_eligible"] is False


def test_unified_loader_path_a_fresh_parquet_path_b_union_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    sec_dir = tmp_path / "prewall-lake" / "public-tables"
    sec_dir.mkdir(parents=True)

    # Seed sec_symbols.parquet and fractional persymbol_unified_summary.parquet
    pl.DataFrame(
        {
            "cik": [1045810, 789019, 19617, 1318605, 34088],
            "symbol": ["NVDA", "MSFT", "JPM", "TSLA", "XOM"],
            "exchange": ["NASDAQ", "NASDAQ", "NYSE", "NASDAQ", "NYSE"],
            "name": ["NVIDIA Corp", "Microsoft Corp", "JPMorgan Chase", "Tesla Inc", "Exxon Mobil"],
            "sic": ["3674", "7372", "6021", "3711", "1311"],
            "category": ["equity", "equity", "equity", "equity", "equity"],
            "entity_type": ["operating", "operating", "operating", "operating", "operating"],
        }
    ).write_parquet(sec_dir / "sec_symbols.parquet")

    pl.DataFrame(
        {
            "symbol": ["NVDA", "MSFT", "JPM", "TSLA"],
            "natr_pct": [0.032, 0.018, 0.015, 0.041],  # repo fractional NATR
            "spread_bps": [4.0, 3.0, 5.0, 6.0],
            "category": ["mega", "mega", "mega", "mega"],
        }
    ).write_parquet(manifests / "persymbol_unified_summary.parquet")

    # Seed mover pools + embedded grand_market_ranking track_only + real source timestamp
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2020-05-01T14:30:00Z",
                "full_market_top_movers": [
                    {
                        "symbol": "NVDA",
                        "last_price": 140.0,
                        "daily_change_pct": 7.2,
                        "tod_rvol": 5.5,
                        "dollar_vol": 9e8,
                    }
                ],
                "early_stage_ignition_movers": [
                    {
                        "symbol": "MSFT",
                        "last_price": 420.0,
                        "daily_change_pct": 3.6,
                        "tod_rvol": 2.8,
                        "dollar_vol": 5e8,
                    }
                ],
                "first_hint_unusual_volume_movers": [
                    {
                        "symbol": "JPM",
                        "last_price": 215.0,
                        "daily_change_pct": 4.1,
                        "tod_rvol": 3.9,
                        "dollar_vol": 3e8,
                    }
                ],
                "unusual_volume_anomalies": [
                    {
                        "symbol": "TSLA",
                        "last_price": 260.0,
                        "daily_change_pct": -5.4,
                        "tod_rvol": 4.0,
                        "dollar_vol": 7e8,
                    }
                ],
                "entries": [
                    {
                        "symbol": "XOM",
                        "price": 115.0,
                        "change_pct": 2.9,
                        "rvol": 2.2,
                        "dollar_vol": 2e8,
                    }
                ],
                "grand_market_ranking": {
                    "track_only_candidates": [
                        {
                            "symbol": "TRACK1",
                            "last_price": 32.0,
                            "daily_change_pct": 5.0,
                            "tod_rvol": 3.1,
                            "dollar_vol": 4e7,
                        }
                    ],
                    "tracks": {
                        "mega_trend_mtf_unanimous": [
                            {
                                "symbol": "MU",
                                "sic": "3674",
                                "last_price": 110.0,
                                "daily_change_pct": 4.5,
                                "tod_rvol": 3.3,
                                "dollar_vol": 3e8,
                            }
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2020-05-01T14:25:00Z",
                "top_candidates": [
                    {
                        "symbol": "NVDA",
                        "confidence_score": 91.0,
                        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                        "volume_breakpoint": {
                            "tod_rvol": 5.5,
                            "vol_buildup_ratio": 2.5,
                            "hidden_volume_ratio": 0.4,
                            "darkpool_trf_ratio": 0.35,
                        },
                        "mtf_mega_trend": {"aligned_intervals_count": 5},
                        "reversal_convergence": {
                            "vwap_dist_natr": 1.1,
                            "wick_rejection_ratio": 0.6,
                        },
                    }
                ],
                "landscape_extreme_movers": [
                    {
                        "symbol": "SOXX",
                        "last_price": 230.0,
                        "daily_change_pct": 4.8,
                        "tod_rvol": 3.2,
                        "dollar_vol": 4e8,
                    }
                ],
                "lossless_high_liq_mid_large_caps": [
                    {
                        "symbol": "SPY",
                        "last_price": 580.0,
                        "daily_change_pct": 1.1,
                        "tod_rvol": 1.5,
                        "dollar_vol": 2e9,
                    }
                ],
                "disarmed_candidates": [
                    {
                        "symbol": "NO_SIC_SYM",
                        "last_price": 12.0,
                        "daily_change_pct": 18.0,
                        "tod_rvol": 9.0,
                        "dollar_vol": 1e7,
                        "disarm_reasons": ["H128_EXTENDED", "LOW_FLOAT"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 977/e34124. A legacy 2020 union is never evidence of a current observation.
    # The same pools and reference tables remain usable for offline research.
    movers = json.loads((manifests / "live_whole_market_movers_manifest.json").read_bytes())
    grand = json.loads((manifests / "grand_market_ranking_manifest.json").read_bytes())
    offline = ranker.compute_all_market_5pillar_polars(
        [
            *(r for pool in movers.values() if isinstance(pool, list) for r in pool),
            *ranker.collect_grand_ranking_pools(movers["grand_market_ranking"]),
            *ranker.collect_grand_ranking_pools(grand),
            {"symbol": "LOWV", "natr_pct": 0.004, "daily_change_pct": 2.0},
        ],
        sec_symbols_df=ranker.load_sec_symbols_table(tmp_path),
        persymbol_df=ranker._load_persymbol_summary_table(tmp_path),
    )
    by_sym = {row["symbol"]: row for row in offline.to_dicts()}
    assert set(by_sym) == {
        "NVDA",
        "MSFT",
        "JPM",
        "TSLA",
        "XOM",
        "SOXX",
        "SPY",
        "NO_SIC_SYM",
        "TRACK1",
        "MU",
        "LOWV",
    }
    assert by_sym["NVDA"]["sector_code"] == "XLK"
    assert by_sym["NVDA"]["subtheme_etf"] == "SOXX"
    assert by_sym["NVDA"]["mtf_aligned_intervals"] == 5
    assert by_sym["NVDA"]["natr_pct"] == pytest.approx(3.2)
    assert by_sym["SOXX"]["is_etf"] and by_sym["SPY"]["is_etf"]
    assert by_sym["NO_SIC_SYM"]["sector_code"] == ranker.UNMAPPED_SECTOR_CODE
    assert by_sym["NO_SIC_SYM"]["disarm_count"] == 2
    assert by_sym["NO_SIC_SYM"]["h128_anti_chase_band"] == "EXTENDED_FADE_RISK"
    assert by_sym["LOWV"]["natr_pct"] == pytest.approx(0.4)
    assert by_sym["LOWV"]["sigma_breakout"] == pytest.approx(5.0)
    assert (
        ranker.compute_polars_duckdb_max_abs_diff(
            offline, ranker.compute_all_market_5pillar_duckdb(offline)
        )
        < 1e-9
    )
    snap = ranker.load_live_all_market_5pillar_snapshot(tmp_path)
    assert snap["as_of_utc"] == "2020-05-01T14:30:00+00:00"
    assert snap["source_path"] in {"STALE", "UNAVAILABLE"}
    assert snap["total_symbols_ranked"] is None
    for extra in ([], ["--verify-parity"]):
        assert ranker.main(["--data-root", str(tmp_path), "--write-parquets", *extra]) == 1
        out = json.loads(capsys.readouterr().out)
        assert out["parity_ok"] is None and out["written"] is None
        assert not (manifests / ranker.LIVE_5PILLAR_PARQUET_FILENAME).exists()
        assert not (manifests / ranker.LIVE_SECTOR_BOARD_PARQUET_FILENAME).exists()


def test_scanner_manifest_dir_resolution_and_atomic_parquet_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TIER0_MANIFEST_DIR", raising=False)
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)

    bare_scanner = ExtremeMoverScanner()
    assert bare_scanner._resolve_all_market_manifest_dir() is None

    # output_path takes priority over unrelated cache/calibration dirs (P1-7)
    out_dir = tmp_path / "out_manifests"
    cache_dir = tmp_path / "cache_dir"
    configured = ExtremeMoverScanner(universe_cache_path=cache_dir / "universe_cache.json")
    assert configured._resolve_all_market_manifest_dir() == cache_dir
    assert (
        configured._resolve_all_market_manifest_dir(
            output_path=out_dir / "live_whole_market_movers_manifest.json"
        )
        == out_dir
    )

    # Standalone sweep captures the full pool but never replaces enriched files.
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    now_utc = datetime(2026, 10, 14, 15, 0, 0, tzinfo=UTC)
    syms_40 = [f"QUAL{i:02d}" for i in range(40)]

    def _make_snap(idx: int) -> Any:
        prev_c = 50.0
        px = round(prev_c * (1.0 + (0.04 + (idx % 7) * 0.01)), 4)
        return SimpleNamespace(
            latest_trade=SimpleNamespace(price=px, timestamp=now_utc),
            latest_quote=SimpleNamespace(
                bid_price=px - 0.02, ask_price=px + 0.02, timestamp=now_utc
            ),
            minute_bar=SimpleNamespace(close=px, volume=50_000.0, timestamp=now_utc),
            daily_bar=SimpleNamespace(
                open=prev_c * 1.01,
                close=px,
                vwap=px * 0.995,
                volume=1_500_000.0,
                timestamp=now_utc,
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev_c,
                volume=300_000.0,
                timestamp=now_utc - timedelta(days=1),
            ),
        )

    class _FakeDataClient:
        def __init__(self, snaps: dict[str, Any]) -> None:
            self._snaps = snaps

        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            req_syms = req.symbol_or_symbols
            return {s: self._snaps[s] for s in req_syms if s in self._snaps}

    scanner_40 = ExtremeMoverScanner(
        data_client=_FakeDataClient({s: _make_snap(i) for i, s in enumerate(syms_40)}),
        universe_cache_path=manifests / "universe_cache.json",
    )
    monkeypatch.setattr(
        ExtremeMoverScanner,
        "_load_nms_universe",
        lambda _self, _now: dict.fromkeys(syms_40, "NASDAQ"),
    )
    monkeypatch.setattr(
        ExtremeMoverScanner,
        "_load_recent_split_factors",
        lambda _self, _now: {},
    )
    monkeypatch.setattr(
        ExtremeMoverScanner,
        "_load_or_fetch_adv20",
        lambda *_a, **_kw: dict.fromkeys(syms_40, 300_000.0),
    )

    capture: list[dict[str, Any]] = []
    top_full, _, summary, _ = scanner_40._sweep_full_market_movers(
        now_utc, "RTH", DataFeed.SIP, max_workers=1, qualifying_out=capture
    )
    assert len(top_full) == 25
    assert len(capture) == summary["qualifying_movers_count"] == 40
    assert not list(manifests.glob("*.parquet"))
    for filename in (
        ranker.LIVE_5PILLAR_PARQUET_FILENAME,
        ranker.LIVE_SECTOR_BOARD_PARQUET_FILENAME,
    ):
        (manifests / filename).write_bytes(b"enriched")
    for universe in ({}, {"NOT_PRESENT": "NASDAQ"}):
        monkeypatch.setattr(ExtremeMoverScanner, "_load_nms_universe", lambda *_, u=universe: u)
        top_empty, _, summary, _ = scanner_40._sweep_full_market_movers(
            now_utc, "RTH", DataFeed.SIP, max_workers=1
        )
        assert top_empty == [] and summary["qualifying_movers_count"] == 0
        assert [p.read_bytes() for p in manifests.glob("*.parquet")] == [b"enriched"] * 2


def test_finos_34_widgets_zero_query_fragment_grafana_3part_fix_and_risk_immutable() -> None:
    client = TestClient(openbb_main.app)
    widgets_resp = client.get("/widgets.json")
    assert widgets_resp.status_code == 200
    widgets = widgets_resp.json()
    assert len(widgets) == 33
    assert "tier0_all_lanes_provenance" in widgets
    assert widgets["tier0_all_lanes_provenance"]["endpoint"] == "tier0/all-lanes-provenance"
    assert widgets["tier0_all_lanes_provenance"]["type"] == "aggrid-table"

    # Invariant: EVERY ONE of the 33 widgets has zero '?'/'#' in endpoint and gridData.w <= 40
    for wid, spec in widgets.items():
        ep = str(spec.get("endpoint") or "")
        assert ep, f"{wid} missing endpoint"
        assert "?" not in ep, f"{wid} endpoint must not contain '?': {ep!r}"
        assert "#" not in ep, f"{wid} endpoint must not contain '#': {ep!r}"
        grid = spec.get("gridData") or {}
        assert 1 <= int(grid.get("w", 0)) <= 40, f"{wid} invalid gridData.w: {grid!r}"

    # Verify Grafana 3-part fix (Mac tunnel :3001 iframe aligned with Optuna/Allure/Dagster):
    graf = widgets["tier0_catalyst_grafana_iframe"]
    assert ":3001" in graf["name"]
    assert (
        graf["endpoint"]
        == "http://127.0.0.1:3001/d/tier0-catalyst-intel/tier-0-sota-catalyst-intelligence"
    )
    assert graf.get("params") == [
        {"paramName": "kiosk", "value": "1", "type": "text", "show": False}
    ]

    perf_specs = perf.build_openbb_catalyst_widget_specs()
    perf_graf = perf_specs["tier0_catalyst_grafana_iframe"]
    assert ":3001" in perf_graf["name"]
    assert "?" not in perf_graf["endpoint"]
    assert perf_graf["endpoint"] == graf["endpoint"]
    assert perf_graf.get("params") == graf["params"]

    compose_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    )
    graf_env = compose_doc["services"]["grafana"]["environment"]
    assert "GF_SECURITY_ALLOW_EMBEDDING=true" in graf_env

    assert "GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer" in graf_env
    assert "127.0.0.1:13001:3000" in compose_doc["services"]["grafana"]["ports"]
    # grafana/grafana v13.3.3 AppChromeService.tsx:260-272 accepts '1' or true.
    for spec in (graf, perf_graf):
        query = urlencode({p["paramName"]: p["value"] for p in spec["params"]})
        url = urlsplit(f"{spec['endpoint']}?{query}")
        assert url.netloc == "127.0.0.1:3001"
        assert parse_qs(url.query)["kiosk"] == ["1"]

    # Verify _OFFICIAL_PORTALS separates WSL +10000 probe_url from Mac tunnel url cleanly:
    local_portals = [p for p in openbb_main._OFFICIAL_PORTALS if p["plane"] == "Local OSI"]
    assert local_portals
    for p in local_portals:
        assert p.get("wsl_probe_url"), p["portal"]
        wsl_cands = openbb_main._resolve_portal_probe_candidates(p, use_wsl=True)
        can_cands = openbb_main._resolve_portal_probe_candidates(p, use_wsl=False)
        if p.get("wsl_port", p["port"]) == p["port"]:
            assert wsl_cands == [("shared", p["probe_url"])]
            assert can_cands == [("shared", p["probe_url"])]
        else:
            assert wsl_cands[0] == ("wsl_+10000", p["wsl_probe_url"])
            assert can_cands[0] == ("canonical", p["probe_url"])
        assert f":{p['port']}" in p["url"]

    # W87 Clean-Reset Operate-mode 2-tab layout (All-in-One + Per-Symbol & Upstream Portals).
    apps = client.get("/apps.json").json()
    assert len(apps) == 1 and len(apps[0]["tabs"]) == 2
    tab_keys = list(apps[0]["tabs"].keys())
    assert tab_keys == [
        "all-in-one-live-ranking-performance",
        "persymbol-and-upstream-portals",
    ]
    tab1 = apps[0]["tabs"]["all-in-one-live-ranking-performance"]
    assert tab1["name"] == "All-in-One Live Ranking & Performance"
    tab1_widgets = [item["i"] for item in tab1["layout"]]
    assert tab1_widgets == [
        "tier0_all_lanes_provenance",
        "tier0_finos_live_after_alert_rank",
        "tier0_finos_all_market_5pillar_movers",
        "tier0_finos_live_movers",
        "tier0_tv_half_auto_tickets",
        "tier0_sim_vs_paper_tca_reconciliation",
        "tier0_first_hint_unusual_volume",
    ]
    tab2 = apps[0]["tabs"]["persymbol-and-upstream-portals"]
    assert tab2["name"] == "Per-Symbol & Upstream Portals"
    tab2_widgets = [item["i"] for item in tab2["layout"]]
    assert tab2_widgets == [
        "tier0_official_portal_directory",
        "tier0_persymbol_e2e_strategy_matrix",
        "tier0_persymbol_tca_parity_strata",
        "tier0_iframe_optuna_dashboard",
        "tier0_iframe_allure_test_report",
        "tier0_iframe_dagster_lineage",
        "tier0_iframe_zensical_adrs",
    ]
    assert all(wid in widgets for wid in [*tab1_widgets, *tab2_widgets])

    # Purge check: zero LIVE widgets, H109..H114, 11-GICS, or banned tokens
    prompts_doc = client.get("/prompts.json").json()
    assert len(prompts_doc) == 3
    for prompt_spec in prompts_doc.values():
        assert prompt_spec["read_only"] is True
        assert prompt_spec["order_execution_allowed"] is False
    apps_and_prompts_text = json.dumps([apps, prompts_doc])
    for banned_ref in (
        "tier0_finos_live_tier1",
        "tier0_paper_farm_status",
        "tier0_finos_live_positions",
        "tier0_persymbol_unified_scorecard",
        "tier0_persymbol_trailing_live_protection",
        "H109",
        "H110",
        "H111",
        "H112",
        "H113",
        "H114",
        "11-GICS",
        "357054653",
        ":2718",
        ":2719",
        ":12720",
        ":16900",
    ):
        assert banned_ref not in apps_and_prompts_text, f"Stale/forbidden ref: {banned_ref}"

    # Verify ZERO overlaps and complete grid alignment across both Operate-mode tabs
    for tab in (tab1, tab2):
        occupied: set[tuple[int, int]] = set()
        for item in tab["layout"]:
            for gx in range(item["x"], item["x"] + item["w"]):
                for gy in range(item["y"], item["y"] + item["h"]):
                    assert (gx, gy) not in occupied, f"Overlap at ({gx},{gy}) in {tab['id']}"
                    occupied.add((gx, gy))
    assert "Sector Focus" not in json.dumps(apps)
    assert not any("sector_rotation" in key for key in widgets)
    for spec in (apps, widgets["tier0_finos_all_market_5pillar_movers"]):
        text = json.dumps(spec).lower()
        assert all(
            word not in text for word in ("sector", "subtheme", "peer", "composite", "pillar_sort")
        )

    # Immutable risk.py SHA-256
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256


def test_finos_wave21_three_endpoints_filters_sorting_and_advisory_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", manifests)

    sample_rows = [
        {
            "symbol": "NVDA",
            "sic": "3674",
            "last_price": 140.0,
            "daily_change_pct": 8.0,
            "tod_rvol": 6.0,
            "dollar_vol": 9e8,
            "catalyst_score": 85.0,
            "confidence_score": 90.0,
            "mtf_aligned_intervals": 5,
        },
        {
            "symbol": "AMD",
            "sic": "3674",
            "last_price": 160.0,
            "daily_change_pct": 4.2,
            "tod_rvol": 3.5,
            "dollar_vol": 4e8,
            "catalyst_score": 50.0,
            "confidence_score": 70.0,
            "mtf_aligned_intervals": 3,
        },
        {
            "symbol": "PENNY",
            "sic": "3674",
            "last_price": 4.5,
            "daily_change_pct": 25.0,
            "tod_rvol": 14.0,
            "dollar_vol": 1e7,
            "catalyst_score": 10.0,
            "confidence_score": 20.0,
            "mtf_aligned_intervals": 1,
        },
        {
            "symbol": "XLK",
            "last_price": 230.0,
            "daily_change_pct": 2.4,
            "tod_rvol": 2.1,
            "dollar_vol": 1e9,
        },
        {
            "symbol": "JPM",
            "sic": "6021",
            "last_price": 215.0,
            "daily_change_pct": -2.5,
            "tod_rvol": 2.8,
            "dollar_vol": 5e8,
            "catalyst_score": 40.0,
            "confidence_score": 60.0,
        },
        {
            "symbol": "SPY",
            "last_price": 580.0,
            "daily_change_pct": 0.9,
            "tod_rvol": 1.4,
            "dollar_vol": 4e9,
        },
    ]
    # 977/e34122-e34125. Deliberately reverse the hidden ranking on a tie.
    sample_rows.extend(
        [
            {"symbol": "ZZZ", "daily_change_pct": 80, "last_price": 30},
            {"symbol": "AAA", "daily_change_pct": 80, "last_price": 30},
            {
                "symbol": "NOCHANGE",
                "daily_change_pct": 0,
                "last_price": 30,
                "is_true_anchored_vwap": True,
                "avwap_dist_pct": 0.0,
            },
            {
                "symbol": "UNMEASURED",
                "last_price": 30,
                "is_true_anchored_vwap": False,
                "avwap_dist_pct": 0.0,
            },
        ]
    )
    df = ranker.compute_all_market_5pillar_polars(sample_rows).sort("symbol", descending=True)
    with monkeypatch.context() as mp_5p:
        mp_5p.setattr(
            openbb_main,
            "_load_finos_all_market_5pillar_snapshot",
            lambda: {
                "source_path": "PARQUET_LIVE",
                "as_of_utc": "2026-12-08T01:01:00+00:00",
                "parquet_age_seconds": 1.0,
                "feed_source": "alpaca_boats",
                "session": "OVERNIGHT",
                "total_symbols_ranked": df.height,
                "price_status": dict.fromkeys(df["symbol"], "CURRENT"),
                "price_age_seconds": dict.fromkeys(df["symbol"], 1.0),
                "measurements": ranker._observed_measurements(sample_rows, df),
                "price_observed_at_utc": dict.fromkeys(df["symbol"], "2026-12-08T01:01:00+00:00"),
                "ranked_df": df,
            },
        )
        client = TestClient(openbb_main.app)
        paths = client.get("/openapi.json").json()["paths"]
        for route in ("/tier0/finos-sector-rotation", "/tier0/finos-sector-rotation-quadrant"):
            assert route not in paths and client.get(route).status_code == 404
        route = "/tier0/finos-all-market-5pillar"
        assert {p["name"] for p in paths[route]["get"]["parameters"]} == {
            "exclude_etf",
            "min_price",
            "limit",
        }
        rows = client.get(route, params={"limit": 0}).json()
        assert len(rows) == df.height
        assert [r["symbol"] for r in rows[:2]] == ["AAA", "ZZZ"]
        assert [(r["symbol"], r["daily_chg_pct"]) for r in rows[-3:]] == [
            ("NOCHANGE", 0.0),
            ("JPM", -2.5),
            ("UNMEASURED", None),
        ]
        assert rows[-3]["avwap_dist_pct"] == 0.0 and rows[-1]["avwap_dist_pct"] is None
        assert all(r["order_eligible"] is False for r in rows)
        for key in rows[0]:
            assert not any(
                w in key
                for w in (
                    "sector",
                    "subtheme",
                    "peer",
                    "score",
                    "rank",
                    "tier",
                    "alpha",
                    "sic",
                    "stage",
                    "band",
                )
            )
        first = client.get(
            route, params={"limit": 1, "pillar_sort": "composite", "sector": "XLK"}
        ).json()[0]
        assert first["symbol"] == "AAA" and first["capped_count"] == len(rows) - 1
        filtered = client.get(route, params={"exclude_etf": True, "min_price": 10}).json()
        assert not {"XLK", "SPY", "PENNY"}.intersection(r["symbol"] for r in filtered)
        assert filtered[0]["below_floor_count"] == 1
        assert filtered[0]["not_stock_count"] == 2
        assert filtered[0]["halted_count"] is filtered[0]["missing_prior_close_count"] is None
    _assert_paper_apps_mounted_widgets_never_read_live_or_mixed_sources(
        tmp_path / "mounted_isolation", monkeypatch
    )


def _assert_paper_apps_mounted_widgets_never_read_live_or_mixed_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every mounted widget, optionsEndpoint, and WS stream in apps.json avoids LIVE/mixed reads."""
    manifests = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    tv_pack = manifests / "tv_sota_pack"
    manifests.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    tv_pack.mkdir(parents=True)
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", manifests)
    monkeypatch.setattr(openbb_main, "LIVE_MANIFEST_DIR", live_dir)
    monkeypatch.setattr(openbb_main, "TV_PACK_DIR", tv_pack)
    monkeypatch.setattr(openbb_main.display_store, "DISPLAY_ROOT", tmp_path / "noesis-openbb")

    forbidden_names = {
        "live_account_tier1_telemetry_manifest.json",
        "paper_farm_live_performance_manifest.json",
        "finos_paper_farm_performance.json",
        "live_lane_performance_manifest.json",
        "persymbol_e2e_2020_2026_manifest.json",
        "compounding_self_reflection_manifest.json",
    }
    # Populate ALL forbidden/mixed files on disk BEFORE arming spies so Path.is_file() is True.
    for fname in forbidden_names:
        payload = {
            "sentinel": "FORBIDDEN_LIVE_OR_MIXED_READ",
            "symbol_catalog": [{"value": "LIVEONLY", "label": "LIVEONLY (LiveTier1)"}],
            "per_symbol_live_tier1": {"LIVEONLY": {"qty": 1}},
        }
        (manifests / fname).write_text(json.dumps(payload), encoding="utf-8")
        (live_dir / fname).write_text(json.dumps(payload), encoding="utf-8")

    read_hits: list[str] = []
    orig_read_text = Path.read_text
    orig_read_bytes = Path.read_bytes
    orig_open = openbb_main.os.open

    def _guard_path(p: Path) -> None:
        resolved_str = str(p)
        if p.name in forbidden_names or str(live_dir) in resolved_str:
            read_hits.append(resolved_str)
            raise AssertionError(f"Forbidden LIVE/mixed read: {resolved_str}")

    def _spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        _guard_path(self)
        return orig_read_text(self, *args, **kwargs)

    def _spy_read_bytes(self: Path) -> bytes:
        _guard_path(self)
        return orig_read_bytes(self)

    def _spy_os_open(path_arg: Any, *args: Any, **kwargs: Any) -> int:
        if isinstance(path_arg, (str, Path)):
            _guard_path(Path(path_arg))
        return orig_open(path_arg, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)
    monkeypatch.setattr(Path, "read_bytes", _spy_read_bytes)
    monkeypatch.setattr(openbb_main.os, "open", _spy_os_open)

    class _FastResp:
        status = 200

        def __enter__(self) -> _FastResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _FastOpener:
        def open(self, *a: Any, **kw: Any) -> _FastResp:
            return _FastResp()

    monkeypatch.setattr(openbb_main.urllib.request, "build_opener", lambda *a, **kw: _FastOpener())

    client = TestClient(openbb_main.app)
    apps = client.get("/apps.json").json()
    widgets = client.get("/widgets.json").json()

    mounted_ids = [item["i"] for tab in apps[0]["tabs"].values() for item in tab["layout"]]
    assert len(mounted_ids) == 14
    col_defs = (
        widgets["tier0_all_lanes_provenance"]
        .get("data", {})
        .get("table", {})
        .get("columnsDefs", [])
    )
    assert any(c.get("field") == "protection_status" and not c.get("hide") for c in col_defs)
    assert any(c.get("field") == "adverse_observed_at_utc" and not c.get("hide") for c in col_defs)
    assert any(
        c.get("field") == "adverse_unverified_reasons" and not c.get("hide") for c in col_defs
    )
    assert any(c.get("hide") is True for c in col_defs)
    for wid in mounted_ids:
        spec = widgets[wid]
        if spec.get("type") == "iframe":
            continue
        ep = "/" + str(spec["endpoint"]).lstrip("/")
        resp = client.get(ep)
        assert resp.status_code == 200, (wid, ep, resp.text)
        assert "FORBIDDEN_LIVE_OR_MIXED_READ" not in resp.text
        assert "LIVEONLY" not in resp.text
        for p in spec.get("params") or []:
            opt_ep = p.get("optionsEndpoint")
            if opt_ep:
                opt_resp = client.get("/" + str(opt_ep).lstrip("/"))
                assert opt_resp.status_code == 200, (wid, opt_ep)
                assert "LiveTier1" not in opt_resp.text
                assert "LIVEONLY" not in opt_resp.text
        stream_ep = (spec.get("data") or {}).get("streamEndpoint")
        if stream_ep:
            with client.websocket_connect(stream_ep) as ws:
                frame = ws.receive_json()
                assert frame.get("op") == "snapshot"
                assert "FORBIDDEN_LIVE_OR_MIXED_READ" not in json.dumps(frame)

    assert read_hits == []
