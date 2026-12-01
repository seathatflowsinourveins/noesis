"""Unit tests for the H124-H126 pre-wall positive-skew falsification suite."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import run_h124_h126_positive_skew_study as study  # noqa: E402


def _bars(**over: list) -> pl.DataFrame:
    base = {
        "symbol": ["AAA"],
        "day": ["2026-01-02"],
        "ts": [1],
        "minute": [600],
        "o": [100.0],
        "h": [100.0],
        "l": [100.0],
        "c": [100.0],
        "vwap": [100.0],
        "vwap_z": [0.0],
        "vbr_3_12": [3.0],
        "rvol_at_time": [3.0],
    }
    base.update(over)
    return pl.DataFrame(base)


def test_stop_to_tape_natr_respects_rule_612_and_native_floor() -> None:
    assert study.stop_pct_to_tape_natr(0.05) == pytest.approx(0.02 / 1.5)
    assert study.stop_pct_to_tape_natr(0.001) == pytest.approx(0.01 / 1.5)
    assert study.stop_pct_to_tape_natr(0.015) == pytest.approx(0.015 / 1.5)


def test_h124_requires_two_to_one_distance_to_stop() -> None:
    far = _bars(c=[97.0], o=[96.0], vwap=[100.0], vwap_z=[-2.5])
    near = _bars(c=[99.0], o=[98.5], vwap=[100.0], vwap_z=[-2.5])
    got = study.h124_entries(far)
    assert got.height == 1 and got["side"][0] == 1
    assert got["stop_pct"][0] <= study.RULE_612_CAP
    dist = abs(100.0 - 97.0) / 97.0
    assert dist / got["stop_pct"][0] >= study.PARAMS["h124"]["min_distance_to_stop"]
    assert study.h124_entries(near).is_empty()


def test_h124_short_fade_needs_down_bar_and_five_minute_cadence() -> None:
    short = _bars(c=[103.0], o=[104.0], vwap=[100.0], vwap_z=[2.4])
    assert study.h124_entries(short)["side"][0] == -1
    assert study.h124_entries(_bars(c=[103.0], o=[104.0], vwap_z=[2.4], minute=[601])).is_empty()
    assert study.h124_entries(_bars(c=[103.0], o=[102.0], vwap_z=[2.4])).is_empty()


def test_h124_exit_emits_only_after_entry_when_vwap_reconciles() -> None:
    entries = pl.DataFrame({"symbol": ["AAA"], "day": ["d"], "ts": [10], "side": [1]})
    x = pl.DataFrame(
        {
            "symbol": ["AAA"] * 3,
            "day": ["d"] * 3,
            "ts": [5, 11, 12],
            "vwap_z": [-0.05, -1.0, -0.1],
        }
    )
    out = study.h124_exits(x, entries)
    assert out["ts"].to_list() == [12]


def test_h125_breakout_needs_full_opening_range_and_rvol() -> None:
    rows = []
    for m, h, low in zip(
        range(571, 576), (101, 102, 101, 100, 101), (99, 99, 98, 99, 99), strict=True
    ):
        rows.append(
            {"minute": m, "h": float(h), "l": float(low), "c": 100.0, "rvol_at_time": 1.0, "ts": m}
        )
    rows.append({"minute": 580, "h": 104.0, "l": 102.0, "c": 103.0, "rvol_at_time": 2.5, "ts": 580})
    rows.append({"minute": 590, "h": 105.0, "l": 103.0, "c": 104.0, "rvol_at_time": 3.0, "ts": 590})
    x = pl.DataFrame(rows).with_columns(
        pl.lit("AAA").alias("symbol"), pl.lit("d").alias("day"), pl.lit(100.0).alias("o")
    )
    daily = pl.DataFrame({"symbol": ["AAA"], "day": ["d"], "atr_pct": [0.04]})
    out = study.h125_entries(x, daily)
    assert out.height == 1 and out["side"][0] == 1 and out["ts"][0] == 580
    assert out["stop_pct"][0] == pytest.approx(0.004)
    assert study.h125_entries(x.filter(pl.col("minute") != 573), daily).is_empty()
    assert study.h125_entries(
        x, daily.with_columns(pl.lit(None, dtype=pl.Float64).alias("atr_pct"))
    ).is_empty()


def test_daily_features_are_strictly_prior_session() -> None:
    n = 260
    days = [f"d{i:03d}" for i in range(n)]
    closes = [100.0 + i for i in range(n)]
    closes[-1] = 1000.0
    daily = pl.DataFrame(
        {
            "symbol": ["AAA"] * n,
            "day": days,
            "o": closes,
            "h": [c + 1 for c in closes],
            "l": [c - 1 for c in closes],
            "c": closes,
        }
    )
    feats = study.daily_features(daily)
    last = feats.filter(pl.col("day") == days[-1]).row(0, named=True)
    assert last["prev_close"] == closes[-2]
    assert last["sma50"] == pytest.approx(sum(closes[-51:-1]) / 50)
    assert last["hi20"] == max(c + 1 for c in closes[-21:-1])
    assert feats.filter(pl.col("day") == days[0])["prev_close"][0] is None


def test_build_tapes_routes_books_and_exits() -> None:
    ent = {
        r: pl.DataFrame(
            {"symbol": ["TSLA", "PLTR"], "ts": [1, 2], "side": [1, -1], "stop_pct": [0.012, 0.03]}
        )
        for r in study.RULES
    }
    exits = {study.H124: pl.DataFrame({"symbol": ["TSLA"], "ts": [9], "side": [1]})}
    tapes = study.build_tapes(ent, exits)
    assert tapes[study.H125, "LONG"]["TSLA"][1][0] == 1
    assert tapes[study.H125, "SHORT"]["PLTR"][2][0] == -1
    assert tapes[study.H125, "SHORT"]["PLTR"][2][3] == pytest.approx(0.02 / 1.5)
    assert tapes[study.H124, "LONG"]["TSLA"][9][:2] == (0, -1)


def _cell(gates: int, safe: bool, unprot: int) -> dict:
    return {"gates_passed_count": gates, "safe": safe, "unprotected_shares_count": unprot}


def test_leg_verdict_requires_all_gates_both_costs_and_zero_unprotected() -> None:
    assert study.leg_verdict({"1x": _cell(6, True, 0), "2x": _cell(6, True, 0)}) == "PROMOTE"
    assert study.leg_verdict({"1x": _cell(6, True, 0), "2x": _cell(5, True, 0)}) == "DISCARD"
    assert study.leg_verdict({"1x": _cell(6, True, 0), "2x": _cell(6, False, 0)}) == "DISCARD"
    assert study.leg_verdict({"1x": _cell(6, True, 3), "2x": _cell(6, True, 0)}) == "DISCARD"


def test_prewall_and_risk_invariants_in_preregistration() -> None:
    assert study.RULE_612_CAP == 0.02
    assert study.BASE["prewall_cutoff_iso"] == "2026-10-15"
    assert study.BASE["paper_only"] is True
    assert study.BASE["live_execution_enabled"] is False
    assert study.opening.WINDOWS["holdout"][1] == "2026-10-15"
    assert len(study.EXPECTED_TEARSHEETS) == 13
