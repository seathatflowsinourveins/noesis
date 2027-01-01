"""Offline deterministic tests for Grand Market Ranking, MTF playback & reversal engine."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.tv_pack_fixtures import scan_json

from tier0_sota import discovery as disc
from tier0_sota.live import paper_farm, runner, scanner

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _build_prewall_bars_with_pm_and_climax(symbol: str = "NVDA") -> pl.DataFrame:
    """Create deterministic 2-day pre-wall 1m bars with PM ignition & RTH climax."""
    rows: list[dict[str, Any]] = []

    def _add(ts_ny_iso: str, o: float, h: float, lo: float, c: float, v: float) -> None:
        dt_utc = datetime.fromisoformat(ts_ny_iso).astimezone(UTC)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": int(dt_utc.timestamp()) * 1_000_000_000,
                "o": o,
                "h": h,
                "l": lo,
                "c": c,
                "v": v,
            }
        )

    # Day 1 (2026-10-14): establish 1D prior bar & baseline volume.
    d1_pm = datetime.fromisoformat("2026-10-14T08:00:00-04:00")
    for m in range(90):
        ts = d1_pm + timedelta(minutes=m)
        px = 100.0 + m * 0.002
        _add(ts.isoformat(), px, px + 0.08, px - 0.08, px + 0.01, 1000.0)
    d1_rth = datetime.fromisoformat("2026-10-14T09:30:00-04:00")
    for m in range(390):
        ts = d1_rth + timedelta(minutes=m)
        px = 100.2 + m * 0.001
        _add(ts.isoformat(), px, px + 0.08, px - 0.08, px + 0.005, 1200.0)

    # Day 2 (2026-10-15): PM extreme volume ignition followed by sustained rally & climax.
    d2_pm = datetime.fromisoformat("2026-10-15T08:00:00-04:00")
    for m in range(90):
        ts = d2_pm + timedelta(minutes=m)
        if m < 25:
            px = 100.6 + m * 0.01
            _add(ts.isoformat(), px, px + 0.06, px - 0.06, px + 0.01, 1000.0)
        elif m == 25:
            _add(ts.isoformat(), 101.0, 102.6, 100.9, 102.5, 12000.0)
        else:
            px = 102.5 + (m - 25) * 0.05
            _add(ts.isoformat(), px - 0.03, px + 0.08, px - 0.05, px + 0.04, 2200.0)

    d2_rth = datetime.fromisoformat("2026-10-15T09:30:00-04:00")
    for m in range(120):
        ts = d2_rth + timedelta(minutes=m)
        if m < 50:
            px = 105.75 + m * 0.02
            _add(ts.isoformat(), px - 0.02, px + 0.08, px - 0.04, px + 0.02, 1800.0)
        elif m == 50:
            # Parabolic climax bar with huge upper rejection wick & extreme volume.
            _add(ts.isoformat(), 106.8, 111.5, 106.5, 107.2, 24000.0)
        elif m == 51:
            # Breakdown confirming reconcile trigger below climax low / 1m EMA5.
            _add(ts.isoformat(), 107.2, 107.3, 105.6, 105.8, 8500.0)
        else:
            px = max(102.0, 105.8 - (m - 51) * 0.06)
            _add(ts.isoformat(), px + 0.04, px + 0.06, px - 0.08, px - 0.04, 2400.0)

    return pl.DataFrame(rows)


def _build_reversal_probe_bars(mode: str, *, symbol: str = "TSLA") -> pl.DataFrame:
    """Build deterministic 1m bars ending in NONE, APPROACHING, AT_SHORT, or AT_LONG."""
    rows: list[dict[str, Any]] = []
    start = datetime.fromisoformat("2026-10-15T09:30:00-04:00")
    for m in range(45):
        ts = start + timedelta(minutes=m)
        px = 200.0 + (m % 4) * 0.04
        rows.append(
            {
                "symbol": symbol,
                "t_ns": int(ts.astimezone(UTC).timestamp()) * 1_000_000_000,
                "o": px - 0.03,
                "h": px + 0.12,
                "l": px - 0.12,
                "c": px + 0.02,
                "v": 1500.0,
            }
        )

    def _push(m_off: int, o: float, h: float, lo: float, c: float, v: float) -> None:
        ts = start + timedelta(minutes=45 + m_off)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": int(ts.astimezone(UTC).timestamp()) * 1_000_000_000,
                "o": o,
                "h": h,
                "l": lo,
                "c": c,
                "v": v,
            }
        )

    if mode == "NONE":
        _push(0, 200.1, 200.22, 200.0, 200.12, 1600.0)
    elif mode == "APPROACHING":
        # Stretched above VWAP (> 1.6 NATR) with moderate volume & early upper wick, no break yet.
        _push(0, 200.2, 201.4, 200.15, 201.35, 3200.0)
        _push(1, 201.35, 202.8, 201.3, 202.7, 3600.0)
        _push(2, 202.7, 204.9, 202.6, 204.0, 4200.0)
    elif mode == "AT_SHORT":
        # Blow-off top > 2.5 NATR with 8x climax volume, >50% upper wick, and 1m break down.
        _push(0, 200.2, 202.5, 200.1, 202.4, 3000.0)
        _push(1, 202.4, 209.5, 202.3, 204.2, 16000.0)
        _push(2, 204.2, 204.3, 201.8, 202.0, 9500.0)
    elif mode == "AT_LONG":
        # Capitulation flush < -2.5 NATR with 8x climax volume, >50% lower wick, and reclaim.
        _push(0, 199.8, 199.9, 197.5, 197.6, 3000.0)
        _push(1, 197.6, 197.8, 190.5, 195.8, 16000.0)
        _push(2, 195.8, 198.4, 195.7, 198.2, 9500.0)
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    return pl.DataFrame(rows)


def test_risk_kernel_sha256_immutable() -> None:
    """Immutable risk kernel SHA-256 must remain byte-identical."""
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256


def test_mtf_volume_playback_strict_causal_pit_and_scarcity() -> None:
    """Causal Polars 1m..1D playback computes PM/RTH events, shrinkage & enforces PIT."""
    df = _build_prewall_bars_with_pm_and_climax("NVDA")
    res = disc.evaluate_symbol_mtf_volume_playback(df, symbol="NVDA")

    assert res["symbol"] == "NVDA"
    assert res["prewall_cutoff_date"] == "2026-10-15"
    assert res["intervals_available_count"] >= 4
    assert 0.0 <= res["mtf_coverage_ratio"] <= 1.0
    assert res["n_ignition_events"] >= 1
    assert res["premarket_ignition_events"] >= 1
    assert res["n_reconcile_events"] >= 1
    assert 0.0 <= res["shrunk_hit_1r_rate"] <= 1.0
    assert 0.0 <= res["shrunk_rule612_survival_rate"] <= 1.0
    assert 0.0 <= res["shrunk_reconcile_hit_rate"] <= 1.0
    assert 0.0 <= res["playback_confidence"] <= 1.0
    assert res["scarcity_tier"] in {"RICH", "MID", "SCARCE", "ULTRA_SCARCE"}

    # Sparse bars must trigger scarcity penalty and Empirical-Bayes shrinkage.
    sparse_df = df.head(12)
    sparse_res = disc.evaluate_symbol_mtf_volume_playback(sparse_df, symbol="NVDA")
    assert sparse_res["scarcity_flag"] is True
    assert sparse_res["scarcity_tier"] == "ULTRA_SCARCE"
    assert sparse_res["playback_confidence"] < 0.50

    # Post-wall timestamp (> 2026-10-15) must fail closed.
    postwall_ns = int(datetime(2026, 10, 16, 14, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    post_df = pl.concat(
        [
            sparse_df,
            pl.DataFrame(
                [
                    {
                        "symbol": "NVDA",
                        "t_ns": postwall_ns,
                        "o": 110.0,
                        "h": 110.5,
                        "l": 109.5,
                        "c": 110.2,
                        "v": 1000.0,
                    }
                ]
            ),
        ]
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(post_df, symbol="NVDA")
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(post_df, symbol="NVDA", fail_closed_postwall=False)


@pytest.mark.parametrize(
    ("counts", "spikes", "reversals"),
    [
        ({"n_ignition_events": 2, "n_reconcile_events": 40}, 2, 40),
        ({"n_ignition_events": 0, "n_reconcile_events": 40}, 0, 40),
        ({"n_ignition_events": 7, "n_reconcile_events": 40}, 7, 40),
        ({"n_ignition_events": 8, "n_reconcile_events": 40}, 8, 40),
        ({"n_ignition_events": 40, "n_reconcile_events": 0}, 40, 0),
        ({"ignition_events": 2, "n_reconcile_events": 40, "playback_event_count": 42}, 2, 40),
        ({"n_ignition_events": 35, "n_reconcile_events": 12, "playback_event_count": 2}, 2, 12),
        # The total stands in for a missing number, as before.
        ({"n_reconcile_events": 40, "playback_event_count": 42}, 42, 40),
        ({"playback_event_count": 42}, 42, 21),
    ],
)
def test_each_rate_counts_only_its_own_events(
    counts: dict[str, int], spikes: int, reversals: int
) -> None:
    """As in `discovery`. And with fewer than 8 spikes there is no leverage (ADR-0040)."""
    rates = {"ignition_1r_hit_rate": 1.0, "ignition_stop_survival_rate": 1.0}
    rates |= {"reconcile_reversal_hit_rate": 1.0}
    mtf = {"mtf_alignment_score": 90.0, "intervals_available_count": 5}
    stats, _, scarce = scanner._compute_scarcity_and_playback_stats({}, counts | rates, {}, mtf)

    def pulled(prior: float, events: int) -> Any:
        return pytest.approx((events + 15 * prior) / (events + 15), abs=1e-4)

    hit, survival = stats["shrunk_hit_1r_rate"], stats["shrunk_rule612_survival_rate"]
    reversal = stats["shrunk_reconcile_hit_rate"]
    assert (hit, survival) == (pulled(0.4095, spikes), pulled(0.7358, spikes))
    assert reversal == pulled(0.5, reversals)
    assert scarce is (spikes < 8)
    confidence = (0.45 * hit + 0.3 * survival + 0.25 * reversal) * min(1, max(0.3, spikes / 8))
    assert stats["playback_confidence"] == pytest.approx(confidence, abs=1e-4)


def test_causal_decisive_reversal_state_classification() -> None:
    """Evaluate NONE, APPROACHING_REVERSAL_POINT, and AT_DECISIVE_REVERSAL (LONG & SHORT)."""
    none_res = disc.evaluate_causal_decisive_reversal_state(
        _build_reversal_probe_bars("NONE"), symbol="TSLA"
    )
    assert none_res["reversal_stage"] == "NONE"
    assert none_res["auto_reverse_ready"] is False

    app_res = disc.evaluate_causal_decisive_reversal_state(
        _build_reversal_probe_bars("APPROACHING"), symbol="TSLA"
    )
    assert app_res["reversal_stage"] == "APPROACHING_REVERSAL_POINT"
    assert app_res["reversal_direction"] == "SHORT"
    assert 40.0 <= app_res["reversal_proximity_score"] <= 100.0
    assert app_res["reconcile_level_px"] > 0.0
    assert app_res["reconcile_distance_pct"] >= 0.0
    assert app_res["auto_reverse_ready"] is False

    short_res = disc.evaluate_causal_decisive_reversal_state(
        _build_reversal_probe_bars("AT_SHORT"), symbol="TSLA"
    )
    assert short_res["reversal_stage"] == "AT_DECISIVE_REVERSAL"
    assert short_res["reversal_direction"] == "SHORT"
    assert short_res["reconcile_confidence"] >= 0.70
    assert short_res["auto_reverse_ready"] is True

    long_res = disc.evaluate_causal_decisive_reversal_state(
        _build_reversal_probe_bars("AT_LONG"), symbol="TSLA"
    )
    assert long_res["reversal_stage"] == "AT_DECISIVE_REVERSAL"
    assert long_res["reversal_direction"] == "LONG"
    assert long_res["reconcile_confidence"] >= 0.70
    assert long_res["auto_reverse_ready"] is True

    # Post-wall observational_only gate check.
    postwall_df = _build_reversal_probe_bars("AT_SHORT").with_columns(
        (pl.col("t_ns") + 45 * 86_400 * 1_000_000_000).alias("t_ns")
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_causal_decisive_reversal_state(postwall_df, symbol="TSLA")
    obs_res = disc.evaluate_causal_decisive_reversal_state(
        postwall_df, symbol="TSLA", fail_closed_postwall=False, observational_only=True
    )
    assert obs_res["reversal_stage"] == "AT_DECISIVE_REVERSAL"


def test_build_grand_market_ranking_contract_and_tracks(tmp_path: pathlib.Path) -> None:
    """Grand ranking populates tracks, disarms false alarms & emits schema v1."""
    out_file = tmp_path / "grand_market_ranking_manifest.json"
    candidates = [
        {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "last_price": 142.50,
            "daily_change_pct": 4.2,
            "dollar_vol": 450_000_000.0,
            "spread_bps": 3.2,
            "tod_rvol": 3.8,
            "bar_vol_ratio": 4.6,
            "vol_zscore": 3.9,
            "vol_buildup_ratio": 2.6,
            "hidden_volume_ratio": 2.4,
            "darkpool_trf_ratio": 0.48,
            "vwap_dist_pct": 1.4,
            "natr_pct": 0.015,
            "technical_alignment_score": 88.0,
            "first_hint_uv_ignition": True,
            "is_flagship_liquid": True,
            "mtf_summary": {
                "mtf_alignment_score": 92.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
            },
            "historical_context": {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "n_ignition_events": 35,
                "n_reconcile_events": 12,
                "ignition_1r_hit_rate": 0.62,
                "ignition_stop_survival_rate": 0.84,
                "reconcile_reversal_hit_rate": 0.72,
            },
        },
        {
            "symbol": "TSLA",
            "exchange": "NASDAQ",
            "last_price": 265.00,
            "daily_change_pct": 7.5,
            "dollar_vol": 320_000_000.0,
            "spread_bps": 4.0,
            "tod_rvol": 3.5,
            "bar_vol_ratio": 5.2,
            "vol_zscore": 3.6,
            "vol_buildup_ratio": 2.1,
            "natr_pct": 0.018,
            "peak_confirmed": True,
            "mtf_summary": {
                "mtf_alignment_score": 25.0,
                "intervals_aligned_long": 1,
                "intervals_aligned_short": 4,
                "intervals_available_count": 5,
            },
            "historical_context": {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "n_ignition_events": 25,
                "n_reconcile_events": 15,
                "ignition_1r_hit_rate": 0.56,
                "ignition_stop_survival_rate": 0.80,
                "reconcile_reversal_hit_rate": 0.74,
            },
        },
        {
            "symbol": "AMD",
            "exchange": "NASDAQ",
            "last_price": 155.00,
            "daily_change_pct": 3.8,
            "dollar_vol": 180_000_000.0,
            "spread_bps": 4.5,
            "tod_rvol": 2.2,
            "bar_vol_ratio": 2.3,
            "vol_zscore": 2.0,
            "natr_pct": 0.015,
            "vwap_dist_pct": 2.8,
            "wick_rejection_ratio": 0.28,
            "is_flagship_liquid": True,
            "mtf_summary": {
                "mtf_alignment_score": 78.0,
                "intervals_aligned_long": 4,
                "intervals_aligned_short": 1,
                "intervals_available_count": 5,
            },
            "historical_context": {
                "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
                "n_ignition_events": 18,
                "n_reconcile_events": 6,
                "ignition_1r_hit_rate": 0.48,
                "ignition_stop_survival_rate": 0.76,
            },
        },
        {
            "symbol": "RKLB",
            "exchange": "NASDAQ",
            "last_price": 24.50,
            "daily_change_pct": 3.2,
            "dollar_vol": 30_000_000.0,
            "spread_bps": 11.0,
            "tod_rvol": 2.6,
            "bar_vol_ratio": 3.1,
            "vol_zscore": 2.6,
            "natr_pct": 0.018,
            "mtf_summary": {
                "mtf_alignment_score": 80.0,
                "intervals_aligned_long": 4,
                "intervals_aligned_short": 0,
                "intervals_available_count": 2,
            },
            "historical_context": {
                "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
                "n_ignition_events": 2,
                "n_reconcile_events": 1,
            },
        },
        {
            "symbol": "MU",
            "exchange": "NASDAQ",
            "last_price": 98.00,
            "daily_change_pct": 2.4,
            "dollar_vol": 140_000_000.0,
            "spread_bps": 5.0,
            "tod_rvol": 2.5,
            "historical_context": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
        },
        {
            "symbol": "WIDESPREAD",
            "exchange": "NASDAQ",
            "last_price": 32.00,
            "daily_change_pct": 4.0,
            "dollar_vol": 20_000_000.0,
            "spread_bps": 48.0,
            "tod_rvol": 3.0,
        },
        {
            "symbol": "PENNY",
            "exchange": "NASDAQ",
            "last_price": 2.15,
            "daily_change_pct": 12.0,
            "dollar_vol": 15_000_000.0,
            "spread_bps": 12.0,
            "tod_rvol": 4.0,
        },
    ]

    tsla_bars_df = _build_reversal_probe_bars("AT_SHORT", symbol="TSLA")
    tsla_bars = [
        SimpleNamespace(
            timestamp=datetime.fromtimestamp(int(r["t_ns"]) / 1e9, tz=UTC),
            open=r["o"],
            high=r["h"],
            low=r["l"],
            close=r["c"],
            volume=r["v"],
        )
        for r in tsla_bars_df.to_dicts()
    ]
    doc = scanner.build_grand_market_ranking(
        candidates,
        bars_map={"TSLA": tsla_bars},
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
        macro_regime=1,
        active_session="PRE_MARKET",
        universe_scanned=12450,
        output_path=out_file,
    )

    assert out_file.is_file()
    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == "tier0.grand-market-ranking.v1"
    assert doc["schema_version"] == "tier0.grand-market-ranking.v1"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert doc["risk_kernel_sha256"] == EXPECTED_RISK_SHA256
    assert doc["universe_scanned"] == 12450

    summary = doc["summary"]
    assert summary["total_candidates"] == 7
    assert summary["disarmed_count"] == 3
    assert summary["early_momentum_count"] == 2
    assert summary["at_reversal_count"] == 1
    assert summary["approaching_reversal_count"] == 1
    assert summary["primary_focus_symbol"] not in {"MU", "WIDESPREAD", "PENNY"}

    top_syms = [r["symbol"] for r in doc["top_candidates"]]
    assert set(top_syms) == {"NVDA", "TSLA", "AMD", "RKLB"}
    assert [r["grand_rank"] for r in doc["top_candidates"]] == [1, 2, 3, 4]
    assert top_syms.index("NVDA") < top_syms.index("RKLB")

    disarmed_syms = {r["symbol"] for r in doc["disarmed_candidates"]}
    assert disarmed_syms == {"MU", "WIDESPREAD", "PENNY"}

    by_sym = {r["symbol"]: r for r in doc["top_candidates"]}
    nvda = by_sym["NVDA"]
    assert nvda["opportunity_track"] == "EARLY_MOMENTUM_IGNITION"
    assert nvda["confidence_tier"] == "DECISIVE_TIER_S"
    assert nvda["volume_breakpoint"]["extreme_early_vol_breakpoint"] is True
    assert nvda["auto_leverage_plan"]["max_leverage_eligible"] is True
    assert nvda["auto_leverage_plan"]["resolved_symbol"] == "NVDL"
    assert nvda["auto_leverage_plan"]["leverage_stage"] == "STAGE1_LEVERAGED_ETF_PROXY"
    assert nvda["lossless_protection"]["unprotected_shares_count"] == 0
    assert nvda["lossless_protection"]["stop_pct"] <= 0.0150
    assert (
        nvda["lossless_protection"]["entry_px"]
        < nvda["lossless_protection"]["be_plus_fee_px"]
        <= nvda["lossless_protection"]["lock_1r_px"]
        <= nvda["lossless_protection"]["lock_2r_px"]
        <= nvda["lossless_protection"]["lock_3r_px"]
    )

    tsla = by_sym["TSLA"]
    assert tsla["opportunity_track"] == "AT_DECISIVE_REVERSAL"
    assert tsla["side"] == "SELL"
    assert tsla["reversal_convergence"]["reversal_stage"] == "AT_DECISIVE_REVERSAL"
    assert tsla["reversal_convergence"]["auto_reverse_ready"] is True
    assert tsla["auto_leverage_plan"]["resolved_symbol"] == "TSLQ"
    assert (
        tsla["lossless_protection"]["entry_px"]
        > tsla["lossless_protection"]["be_plus_fee_px"]
        >= tsla["lossless_protection"]["lock_1r_px"]
        >= tsla["lossless_protection"]["lock_2r_px"]
        >= tsla["lossless_protection"]["lock_3r_px"]
    )

    amd = by_sym["AMD"]
    assert amd["opportunity_track"] == "APPROACHING_REVERSAL_POINT"
    assert amd["reversal_convergence"]["auto_reverse_ready"] is False

    rklb = by_sym["RKLB"]
    assert rklb["playback_scarcity"]["scarcity_tier"] in {"SCARCE", "ULTRA_SCARCE"}
    assert rklb["auto_leverage_plan"]["max_leverage_eligible"] is False
    assert rklb["auto_leverage_plan"]["blocked_reason"] == "SCARCE_PLAYBACK_HISTORY"

    # Missing same-clock volume must not turn a minute surge into leverage or a rocket.
    minute = {
        "symbol": "TWIN",
        "last_price": 118.72,
        "daily_change_pct": 4.0,
        "dollar_vol": 60_000_000.0,
        "spread_bps": 5.0,
        "volume_source": "session_bars",
        "tod_rvol": None,
        "rvol_normalized": 3.51,
        "bar_vol_ratio": 1.0,
        "vol_zscore": 2.6,
        "vol_buildup_ratio": 1.9,
    }
    for session in ("pre_market", "OVERNIGHT"):
        for ratio in (3.51, 5.5):
            probe = minute | {"rvol_normalized": ratio}
            if ratio == 5.5:
                probe.update(adv_20=500_000.0, vol_buildup_ratio=1.0, vol_zscore=1.0)
            # The non-scarce flagship would otherwise qualify for a leveraged proxy.
            flagship = candidates[0] | probe | {"symbol": "NVDA", "dollar_vol": 450_000_000.0}
            ranking = scanner.build_grand_market_ranking(
                [probe, flagship],
                active_session=session,
                market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
                macro_regime=1,
            )
            rows = {
                r["symbol"]: r for r in ranking["top_candidates"] + ranking["disarmed_candidates"]
            }
            assert rows["TWIN"]["opportunity_quality_score"] == 50.9
            for item in rows.values():
                assert item["volume_breakpoint"]["tod_rvol"] is None
                assert item["volume_breakpoint"]["extreme_early_vol_breakpoint"] is False
                assert item["early_momentum_rocket"] is False
                assert "landscape_extreme_movers" not in item["list_memberships"]
            assert not ranking["landscape_extreme_movers"]
            plan = rows["NVDA"]["auto_leverage_plan"]
            assert plan["max_leverage_eligible"] is False
            assert plan["leverage_stage"] == "STANDARD_1X"
            assert plan["blocked_reason"] == "NO_EXTREME_VOL_OR_RECONCILE_TRIGGER"

    stale = minute | {"early_extreme_volume_confirmed": True, "rvol_normalized": None, "rvol": 3.51}
    assert not scanner._build_volume_breakpoint_payload(
        stale, active_session="pre_market", chg=4.0
    )["extreme_early_vol_breakpoint"]
    # Bar evidence remains independently usable. A real ToD observation still takes precedence.
    strong = minute | {
        "bar_vol_ratio": 3.5,
        "vol_zscore": 3.0,
        "mtf_summary": {"mtf_alignment_score": 80.0},
    }
    assert scanner._build_volume_breakpoint_payload(strong, active_session="pre_market", chg=4.0)[
        "extreme_early_vol_breakpoint"
    ]
    for attrs, confirmed in (
        ({"session": "pre_market", "rvol_baseline_source": "same_session_minutes"}, False),
        ({"session": "RTH", "rvol_baseline_source": "same_session_minutes"}, False),
        ({"session": "RTH"}, True),
        ({"session": "PRE_MARKET", "tod_rvol": 2.5}, True),
    ):
        entry = strong | attrs
        bundle = scanner.build_live_lane_preset_bundle({"entries": [entry]})
        assert bundle["top_potential_symbols"][0]["early_extreme_volume_confirmed"] is confirmed
        _, hints, _ = scanner.compute_first_hint_unusual_volume_movers(
            [entry], playback_by_symbol={}
        )
        assert hints[0]["early_extreme_volume_confirmed"] is confirmed
        if not confirmed:
            assert hints[0]["tod_rvol"] is None
            assert hints[0]["rvol"] == 3.51
            assert hints[0]["rvol_baseline_source"] == "same_session_minutes"
            assert not any(t.startswith("tod_rvol") for t in hints[0]["ignition_triggers"])


def test_scanner_scan_emits_and_embeds_grand_market_ranking(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ExtremeMoverScanner.scan writes grand_market_ranking_manifest.json & embeds it."""
    now_utc = datetime(2026, 10, 15, 14, 35, tzinfo=UTC)
    bars_start = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=25)

    def _make_bars(base_px: float, drift: float, vol: float) -> list[SimpleNamespace]:
        out: list[SimpleNamespace] = []
        for idx in range(25):
            px = base_px + idx * drift
            out.append(
                SimpleNamespace(
                    timestamp=bars_start + timedelta(minutes=idx),
                    open=px - 0.05,
                    high=px + 0.15,
                    low=px - 0.10,
                    close=px,
                    volume=vol * (3.5 if idx == 24 else 1.0),
                )
            )
        return out

    bars_by_sym = {
        "SPY": _make_bars(580.0, 0.05, 50_000.0),
        "QQQ": _make_bars(500.0, 0.06, 45_000.0),
        "SOXX": _make_bars(230.0, 0.04, 25_000.0),
        "RSP": _make_bars(175.0, 0.02, 15_000.0),
        "NVDA": _make_bars(138.0, 0.22, 120_000.0),
    }

    def _snap(px: float, prev: float, dvol: float, bid: float, ask: float) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=px),
            latest_quote=SimpleNamespace(timestamp=now_utc, bid_price=bid, ask_price=ask),
            daily_bar=SimpleNamespace(
                timestamp=now_utc,
                open=prev * 1.01,
                high=px + 0.2,
                low=prev,
                close=px,
                volume=dvol,
                vwap=px * 0.99,
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev, volume=dvol * 0.35, timestamp=now_utc - timedelta(days=1)
            ),
        )

    snaps = {
        "SPY": _snap(581.2, 578.0, 15_000_000.0, 581.18, 581.22),
        "QQQ": _snap(501.5, 498.0, 12_000_000.0, 501.48, 501.52),
        "SOXX": _snap(231.0, 229.0, 2_000_000.0, 230.97, 231.03),
        "RSP": _snap(175.5, 174.8, 1_500_000.0, 175.48, 175.52),
        "NVDA": _snap(143.5, 137.0, 18_000_000.0, 143.48, 143.52),
    }

    class _FakeScreener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[SimpleNamespace(symbol="NVDA", price=143.5, percent_change=4.74)],
                losers=[],
            )

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(symbol="NVDA", volume=18_000_000.0, trade_count=50_000)
                ]
            )

    class _FakeData:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            data = {s: bars_by_sym[s] for s in req.symbol_or_symbols if s in bars_by_sym}
            return SimpleNamespace(data=data)

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _FakeTrading:
        def _asset(self, s: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=s,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in ("SPY", "QQQ", "SOXX", "RSP", "NVDA")]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return self._asset(str(sym).upper())

    monkeypatch.setattr(
        scanner,
        "load_historical_edge_bridge",
        lambda **_kw: (
            {
                "NVDA": {
                    "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                    "n_ignition_events": 30,
                    "n_reconcile_events": 10,
                    "ignition_1r_hit_rate": 0.60,
                    "ignition_stop_survival_rate": 0.85,
                    "reconcile_reversal_hit_rate": 0.70,
                }
            },
            {"pit_safe": True},
        ),
    )

    out_movers = tmp_path / "live_whole_market_movers_manifest.json"
    sc = scanner.ExtremeMoverScanner(
        screener_client=_FakeScreener(),
        data_client=_FakeData(),
        trading_client=_FakeTrading(),
        pin_symbols=("NVDA",),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "universe_cache.json",
        split_cache_path=tmp_path / "split_cache.json",
        adv20_cache_path=tmp_path / "adv20_cache.json",
        multi_interval_manifest_path=tmp_path / "multi_interval.json",
    )
    doc = sc.scan(top_k=10, output_path=out_movers, now_utc=now_utc)

    grand_file = tmp_path / "grand_market_ranking_manifest.json"
    assert out_movers.is_file()
    assert grand_file.is_file()
    assert "grand_market_ranking" in doc
    gmr = doc["grand_market_ranking"]
    assert gmr["schema_version"] == "tier0.grand-market-ranking.v1"
    assert gmr["paper_only"] is True
    assert gmr["live_execution_enabled"] is False
    assert gmr["risk_kernel_sha256"] == EXPECTED_RISK_SHA256
    assert gmr["summary"]["primary_focus_symbol"] == "NVDA"
    assert json.loads(grand_file.read_text(encoding="utf-8")) == gmr

    # Wave 2 shared ranking gate: synthetic now_utc produces host_clock_read=False -> fails closed!
    rows_unverified = paper_farm._paper_scanner_rows(doc, {})
    assert rows_unverified["NVDA"]["grand_rank"] == 1
    assert rows_unverified["NVDA"]["crash_detected"] is False
    assert rows_unverified["NVDA"]["shared_ranking_gate_source_available"] is False
    assert (
        rows_unverified["NVDA"]["shared_ranking_gate_source_reason"]
        == "UNAVAILABLE_CLOCK_UNVERIFIED"
    )
    assert rows_unverified["NVDA"]["extreme_mover_eligible"] is False

    # With OS-independent verified same-timebase clock evidence, paper routing admits NVDA.
    from tier0_sota.live import ranking_contract as rc_mod

    live_dt = datetime.now(UTC) - timedelta(seconds=10)
    obs_dt = live_dt + timedelta(seconds=2)
    live_gen = live_dt.isoformat()
    boot_id = "00000000-0000-4000-8000-000000000001"
    timebase = f"linux-boottime:{boot_id}"
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    ld, od = live_dt - epoch, obs_dt - epoch
    live_wall_ns = ((ld.days * 86_400 + ld.seconds) * 1_000_000 + ld.microseconds) * 1_000
    obs_wall_ns = ((od.days * 86_400 + od.seconds) * 1_000_000 + od.microseconds) * 1_000
    verified_clock = {
        "generated_at_utc": live_gen,
        "scan_code_digest": gmr["scan_code_digest"],
        "wall_utc": live_gen,
        "wall_ns": live_wall_ns,
        "boot_id": boot_id,
        "boottime_ns": 10_000_000_000,
        "monotonic_ns": 10_000_000_000,
        "clock_resolution_us": 1,
        "timebase_id": timebase,
        "relative_error_bound_us": None,
        "bound_provenance": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_expires_at_utc": None,
        "host_clock_read": True,
    }
    det_obs = {
        "observer_id": "test_grand_market_ranking_observer",
        "wall_utc": obs_dt.isoformat(),
        "wall_ns": obs_wall_ns,
        "boot_id": boot_id,
        "boottime_ns": 12_000_000_000,
        "monotonic_ns": 12_000_000_000,
        "clock_resolution_us": 1,
        "timebase_id": timebase,
        "relative_error_bound_us": None,
        "bound_provenance": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_expires_at_utc": None,
        "host_clock_read": True,
    }
    monkeypatch.setattr(rc_mod, "capture_observer_clock_evidence", lambda **_k: det_obs)
    doc_verified = {
        **doc,
        "generated_at_utc": live_gen,
        "scan_clock_evidence": verified_clock,
        "grand_market_ranking": {
            **gmr,
            "generated_at_utc": live_gen,
            "scan_clock_evidence": verified_clock,
        },
    }
    rows = paper_farm._paper_scanner_rows(doc_verified, {})
    assert rows["NVDA"]["shared_ranking_gate_source_available"] is True
    assert rows["NVDA"]["extreme_mover_eligible"] is True
    clients = {
        acct: FaultInjectingAlpacaSim(start=now_utc) for acct in paper_farm.ALPACA_LANE_PROFILES
    }
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(farm, now_utc, "RTH", publish=False)
    plan = farm.route_situations(
        rows["NVDA"],
        rows,
        macro_regime=doc["macro_regime"]["regime"],
        session=rows["NVDA"]["session"],
        market_indicator_mtf_sync=doc["market_indicator_mtf_sync"],
    )
    assert isinstance(plan, paper_farm.PaperLaneEntryPlan)


def _leverage_row(volume: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "symbol": "NVDA",
        "last_price": 142.5,
        "daily_change_pct": 4.0,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 3.0,
        "vwap_dist_pct": 1.0,
        "vol_buildup_ratio": 1.8,
        "mtf_summary": {"mtf_alignment_score": 92.0, "intervals_aligned_long": 5},
        "mtf_intervals_available": 5,
        "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
        "n_ignition_events": 35,
        "ignition_1r_hit_rate": 0.62,
    } | dict(zip(("bar_vol_ratio", "tod_rvol", "vol_zscore"), volume, strict=True))


@pytest.mark.parametrize(
    ("session", "volume", "more", "leverage"),
    [
        # Volume against the bars before it, against the same time of day, and as a z-score.
        ("PRE_MARKET", (3.0, 1.0, 2.5), {}, 2.0),
        ("PRE_MARKET", (1.0, 2.0, 2.5), {}, 2.0),
        ("PRE_MARKET", (2.99, 1.99, 2.5), {}, 1.0),
        ("PRE_MARKET", (3.0, 2.0, 2.49), {}, 1.0),
        ("RTH", (2.5, 1.5, 0.0), {}, 2.0),
        ("RTH", (3.0, 1.0, 2.0), {}, 2.0),
        ("RTH", (2.49, 1.5, 0.0), {}, 1.0),
        ("RTH", (2.5, 1.49, 0.0), {}, 1.0),
        ("RTH", (3.0, 1.0, 1.99), {}, 1.0),
        # Eight recorded events. Confidence 80.08 and 79.99. Quality 82.8 and 81.9.
        ("RTH", (3.0, 1.5, 2.0), {"n_ignition_events": 8}, 2.0),
        ("RTH", (3.0, 1.5, 2.0), {"n_ignition_events": 7}, 0.5),
        ("RTH", (3.0, 1.0, 2.0), {"ignition_1r_hit_rate": 0.29}, 2.0),
        ("RTH", (3.0, 1.0, 2.0), {"ignition_1r_hit_rate": 0.28}, 1.0),
        ("RTH", (3.0, 1.5, 2.0), {"mtf_intervals_available": 3, "historical_edge_tier": ""}, 2.0),
        ("RTH", (3.0, 1.5, 2.0), {"spread_bps": 9.0}, 1.0),
    ],
)
def test_leverage_limits_are_the_frozen_numbers(
    session: str, volume: tuple[float, float, float], more: dict[str, Any], leverage: float
) -> None:
    """The ten numbers of ADR-0044 at their edges."""
    row = _leverage_row(volume) | more
    doc = scanner.build_grand_market_ranking([row], active_session=session)
    (ranked,) = doc["top_candidates"] + doc["disarmed_candidates"]
    assert ranked["auto_leverage_plan"]["target_leverage_factor"] == leverage
    events, rate = row["n_ignition_events"], row["ignition_1r_hit_rate"]
    pulled = (events * rate + 15 * 0.4095) / (events + 15)
    assert ranked["playback_scarcity"]["shrunk_hit_1r_rate"] == pytest.approx(pulled, abs=1e-4)


def test_a_study_file_at_the_old_place_changes_no_number(tmp_path: pathlib.Path) -> None:
    """Until #782 this file could ask for nine recorded events instead of eight."""
    study = tmp_path / "manifests" / "grand_reversal_playback_study.json"
    study.parent.mkdir()
    limits = {"scarcity_and_auto_leverage_gating": {"min_events_for_max_leverage": 9}}
    study.write_text(
        json.dumps({"prewall_cutoff_iso": "2026-10-01", "calibrated_thresholds": limits})
    )
    code = (
        "import json, sys\n"
        "from tier0_sota.live import scanner\n"
        "row = json.loads(sys.argv[1])\n"
        "doc = scanner.build_grand_market_ranking([row], active_session='RTH')\n"
        "print(doc['top_candidates'][0]['auto_leverage_plan']['target_leverage_factor'])\n"
    )
    row = _leverage_row((3.0, 1.5, 2.0)) | {"n_ignition_events": 8}
    # The scanner fixes its data folder when it is imported, so it gets a process of its own.
    done = subprocess.run(
        [sys.executable, "-c", code, json.dumps(row)],
        env=os.environ | {"PYTHONPATH": str(REPO_ROOT / "src"), "TIER0_DATA_ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert float(done.stdout.split()[-1]) == 2.0


def test_grand_market_ranking_e2e_scanner_to_paper_tickets_and_mcp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E: scanner.build_grand_market_ranking -> paper_farm -> tickets -> nautilus_mcp_server."""
    import scripts.nautilus_mcp_server as mcp_srv

    from tier0_sota.live import paper_farm
    from tier0_sota.tv import tickets

    manifests = tmp_path / "manifests"
    tv_pack = manifests / "tv_sota_pack"
    manifests.mkdir(parents=True)
    tv_pack.mkdir(parents=True)

    now_utc = datetime(2026, 10, 1, 13, 15, tzinfo=UTC)
    candidates = [
        {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 140.0,
            "dollar_vol": 250_000_000.0,
            "spread_bps": 4.0,
            "daily_change_pct": 6.5,
            "session": "PRE_MARKET",
            "tod_rvol": 4.2,
            "bar_vol_ratio": 4.5,
            "vol_zscore": 3.4,
            "vol_buildup_ratio": 2.9,
            "hidden_volume_ratio": 2.3,
            "darkpool_trf_ratio": 0.56,
            "natr_pct": 0.021,
            "is_flagship_liquid": True,
            "mtf_aligned_count": 5,
            "mtf_summary": {
                "mtf_alignment_score": 92.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
            },
            "extreme_early_vol_breakpoint": True,
            "extreme_mover_eligible": True,
            "historical_context": {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "n_ignition_events": 30,
                "n_reconcile_events": 12,
                "ignition_1r_hit_rate": 0.62,
                "ignition_stop_survival_rate": 0.85,
                "reconcile_reversal_hit_rate": 0.71,
                "max_bar_close_utc": "2026-09-30T20:00:00+00:00",
            },
        },
        {
            "symbol": "AMD",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 165.0,
            "dollar_vol": 140_000_000.0,
            "spread_bps": 5.5,
            "daily_change_pct": 4.2,
            "session": "PRE_MARKET",
            "tod_rvol": 2.8,
            "bar_vol_ratio": 2.7,
            "vol_zscore": 2.2,
            "natr_pct": 0.018,
            "extreme_mover_eligible": True,
            "reversal_convergence": {
                "reversal_stage": "APPROACHING_REVERSAL_POINT",
                "reversal_direction": "SHORT",
                "reversal_proximity_score": 76.0,
                "vwap_dist_natr": 1.85,
                "reconcile_level_px": 161.2,
                "reconcile_distance_pct": 2.3,
                "reconcile_confidence": 0.72,
                "auto_reverse_ready": False,
            },
            "historical_context": {
                "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
                "n_ignition_events": 20,
                "n_reconcile_events": 8,
                "max_bar_close_utc": "2026-09-30T20:00:00+00:00",
            },
        },
        {
            "symbol": "MU",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 98.0,
            "dollar_vol": 120_000_000.0,
            "spread_bps": 6.0,
            "daily_change_pct": 2.1,
            "session": "PRE_MARKET",
            "tod_rvol": 2.4,
            "extreme_mover_eligible": True,
            "historical_context": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
        },
    ]

    grand_path = manifests / "grand_market_ranking_manifest.json"
    grand_doc = scanner.build_grand_market_ranking(
        candidates,
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
        macro_regime=1,
        active_session="PRE_MARKET",
        universe_scanned=11200,
        generated_at_utc=now_utc.isoformat(),
        output_path=grand_path,
    )
    assert grand_doc["summary"]["primary_focus_symbol"] == "NVDA"
    assert grand_doc["paper_only"] is True
    assert grand_doc["live_execution_enabled"] is False
    assert grand_doc["risk_kernel_sha256"] == EXPECTED_RISK_SHA256

    movers_path = manifests / "live_whole_market_movers_manifest.json"
    movers_doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_utc.isoformat(),
        "active_session": "PRE_MARKET",
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": 18.0},
        "entries": candidates,
        "first_hint_summary": {"eligible_count": 2},
        "first_hint_unusual_volume_movers": [candidates[0], candidates[1]],
        "grand_market_ranking": grand_doc,
    }
    movers_path.write_text(scan_json(movers_doc, indent=2), encoding="utf-8")

    # 1) Paper farm ingestion quarantines disarmed MU and keeps NVDA grand-ranking fields.
    paper_rows = paper_farm._paper_scanner_rows(movers_doc, {})
    assert paper_rows["MU"]["extreme_mover_eligible"] is False
    assert paper_rows["NVDA"]["auto_leverage_plan"]["resolved_symbol"] == "NVDL"
    assert paper_rows["NVDA"]["lossless_protection"]["unprotected_shares_count"] == 0

    # 2) TV tickets pack consumes grand_market_ranking and emits watchlists & TvAlertV1 alerts.
    tickets.refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=tv_pack,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_utc,
    )
    wl_txt = (tv_pack / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    assert "###00_GRAND_RANK_MEGA_TREND_TOP" in wl_txt
    assert "###01_LANDSCAPE_EXTREME_MOVERS" in wl_txt
    assert "###02_LOSSLESS_HIGH_LIQ_MID_LARGE_CAPS" in wl_txt
    assert "###03_DECISIVE_REVERSAL_WATCH" in wl_txt
    assert "NASDAQ:NVDA" in wl_txt
    assert "NASDAQ:MU" not in wl_txt
    assert (tv_pack / "tier0_sota_tv_landscape_extreme_movers_live.txt").is_file()
    assert (tv_pack / "tier0_sota_tv_high_liq_mid_large_caps_live.txt").is_file()

    bp = json.loads((tv_pack / "tv_layout_blueprints.json").read_text(encoding="utf-8"))
    assert bp["primary_focus_symbol"] == "NASDAQ:NVDA"
    alerts_doc = json.loads((tv_pack / "tv_grand_rank_alerts.json").read_text(encoding="utf-8"))
    assert alerts_doc["alerts_count"] >= 2
    assert alerts_doc["live_execution_enabled"] is False
    assert alerts_doc["unprotected_shares_count"] == 0

    # 3) 1000 RPM workflow manifest consumes grand_market_ranking_manifest.json cleanly.
    from tier0_sota.live import workflow_manifest

    wf_path = manifests / "1000rpm_lossless_workflow_manifest.json"
    _wf_out, wf_doc = workflow_manifest.write_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path, manifest_dir=manifests, output_path=wf_path, now_utc=now_utc
    )
    assert wf_doc["grand_ranking_gain_protect"]["available"] is True
    assert wf_doc["grand_ranking_gain_protect"]["exit_reserve_rpm"] >= 100
    assert wf_doc["grand_ranking_gain_protect"]["unprotected_shares_count"] == 0

    # 4) FastMCP snapshot reads confined manifests & surfaces unified Grand Ranking + sync status.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    from functools import partial

    monkeypatch.setattr(
        mcp_srv, "read_ticket_pack", partial(tickets.read_ticket_pack, now_utc=now_utc)
    )
    snap = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot(limit=5)
    assert snap["ok"] is True
    assert snap["read_only"] is True
    assert snap["broker_calls"] == 0
    assert snap["live_execution_enabled"] is False
    assert snap["grand_market_ranking"]["present"] is True
    assert snap["grand_market_ranking"]["summary"]["primary_focus_symbol"] == "NVDA"
    assert snap["mega_trend_mtf_unanimous"]
    assert snap["landscape_extreme_movers"]
    assert snap["lossless_high_liq_mid_large_caps"]
    assert snap["lossless_1000rpm_gain_protect"]["available"] is True
    assert snap["decisive_summary"]["primary_focus_symbol"] == "NVDA"
    assert snap["approaching_reversals"][0]["symbol"] == "AMD"
    assert snap["tv_sync_status"]["grand_rank_alerts_count"] == alerts_doc["alerts_count"]
    assert snap["tv_sync_status"]["zero_cdp"] is True


def test_causal_mtf_mega_trend_unanimous_5_of_5_and_pit() -> None:
    """Causal 1m/5m/15m/1h/1D mega-trend detects 5/5 unanimous trend & enforces PIT."""
    rows: list[dict[str, Any]] = []
    # Day 1 prior baseline close around 5.00
    d1_start = datetime.fromisoformat("2026-10-14T09:30:00-04:00")
    for m in range(390):
        ts = d1_start + timedelta(minutes=m)
        px = 4.90 + m * 0.00025
        rows.append(
            {
                "symbol": "RETO",
                "t_ns": int(ts.astimezone(UTC).timestamp()) * 1_000_000_000,
                "o": px,
                "h": px + 0.02,
                "l": px - 0.02,
                "c": px,
                "v": 1500.0,
            }
        )
    # Day 2 steady 120m bull climb above prior close, VWAP & EMAs across 1m/5m/15m/1h/1D
    d2_start = datetime.fromisoformat("2026-10-15T09:30:00-04:00")
    for m in range(120):
        ts = d2_start + timedelta(minutes=m)
        px = 5.48 + m * 0.012
        rows.append(
            {
                "symbol": "RETO",
                "t_ns": int(ts.astimezone(UTC).timestamp()) * 1_000_000_000,
                "o": px - 0.005,
                "h": px + 0.015,
                "l": px - 0.01,
                "c": px + 0.005,
                "v": 15_000.0 + m * 120.0,
            }
        )
    df = pl.DataFrame(rows)
    res = disc.evaluate_causal_mtf_mega_trend(df, symbol="RETO")
    assert res["aligned"] is True
    assert res["aligned_intervals_count"] == 5
    assert res["total_intervals"] == 5
    assert res["agreement_ratio"] == 1.0
    assert res["mega_trend_tier"] == "UNANIMOUS_5_OF_5_MEGA_TREND"
    assert res["direction"] == "LONG"

    post_df = df.with_columns((pl.col("t_ns") + 10 * 86_400 * 1_000_000_000).alias("t_ns"))
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_causal_mtf_mega_trend(post_df, symbol="RETO")


def test_reto_early_momentum_rocket_and_dual_list_separation() -> None:
    """RETO rocket ($5.48->$14.54, 5/5 MTF, 6.9bps) enters landscape; mid-large caps separate."""
    candidates = [
        {
            "symbol": "RETO",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 6.30,
            "prior_close": 5.48,
            "daily_change_pct": 14.96,
            "dollar_vol": 372_000_000.0,
            "spread_bps": 6.9,
            "tod_rvol": 28.5,
            "bar_vol_ratio": 5.8,
            "vol_zscore": 4.9,
            "vol_buildup_ratio": 3.4,
            "adv_20": 350_000.0,
            "thin_prior_adv20": True,
            "natr_pct": 0.045,
            "mtf_summary": {
                "mtf_alignment_score": 96.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
                "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
            },
            "historical_context": {
                "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
                "n_ignition_events": 12,
                "n_reconcile_events": 4,
            },
        },
        {
            "symbol": "RETO_EXP",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 14.54,
            "prior_close": 5.48,
            "daily_change_pct": 165.33,
            "dollar_vol": 372_000_000.0,
            "spread_bps": 6.9,
            "tod_rvol": 42.0,
            "bar_vol_ratio": 6.4,
            "vol_zscore": 5.2,
            "vol_buildup_ratio": 4.1,
            "adv_20": 350_000.0,
            "thin_prior_adv20": True,
            "natr_pct": 0.060,
            "mtf_summary": {
                "mtf_alignment_score": 98.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
                "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
            },
            "historical_context": {
                "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
                "n_ignition_events": 12,
                "n_reconcile_events": 4,
            },
        },
        {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 142.0,
            "daily_change_pct": 4.8,
            "dollar_vol": 480_000_000.0,
            "spread_bps": 3.0,
            "tod_rvol": 3.9,
            "bar_vol_ratio": 4.4,
            "vol_zscore": 3.5,
            "vol_buildup_ratio": 2.5,
            "natr_pct": 0.016,
            "is_flagship_liquid": True,
            "mtf_summary": {
                "mtf_alignment_score": 94.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
                "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
            },
            "historical_context": {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "n_ignition_events": 35,
                "n_reconcile_events": 12,
                "ignition_1r_hit_rate": 0.62,
                "ignition_stop_survival_rate": 0.86,
            },
        },
        {
            "symbol": "ANT",
            "exchange": "NYSE",
            "side": "BUY",
            "last_price": 42.50,
            "daily_change_pct": 5.1,
            "dollar_vol": 65_000_000.0,
            "spread_bps": 9.5,
            "tod_rvol": 3.1,
            "bar_vol_ratio": 3.3,
            "vol_zscore": 2.7,
            "vol_buildup_ratio": 2.1,
            "natr_pct": 0.019,
            "mtf_summary": {
                "mtf_alignment_score": 84.0,
                "intervals_aligned_long": 4,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
                "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 0},
            },
            "historical_context": {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "n_ignition_events": 20,
                "n_reconcile_events": 6,
            },
        },
        {
            "symbol": "SLGL",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 8.40,
            "daily_change_pct": 45.0,
            "dollar_vol": 18_000_000.0,
            "spread_bps": 218.0,
            "tod_rvol": 12.0,
            "mtf_summary": {
                "mtf_alignment_score": 90.0,
                "intervals_aligned_long": 5,
                "intervals_aligned_short": 0,
                "intervals_available_count": 5,
            },
        },
        {
            "symbol": "MU",
            "exchange": "NASDAQ",
            "side": "BUY",
            "last_price": 98.0,
            "daily_change_pct": 3.0,
            "dollar_vol": 120_000_000.0,
            "spread_bps": 5.0,
            "tod_rvol": 2.6,
            "historical_context": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
        },
    ]

    doc = scanner.build_grand_market_ranking(
        candidates,
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
        macro_regime=1,
        active_session="RTH",
        universe_scanned=12500,
    )

    summary = doc["summary"]
    assert summary["mega_trend_unanimous_count"] == 4
    assert summary["landscape_extreme_movers_count"] == 4
    assert summary["lossless_high_liq_mid_large_caps_count"] == 2
    assert summary["disarmed_count"] == 2

    landscape_syms = [r["symbol"] for r in doc["landscape_extreme_movers"]]
    mid_large_syms = [r["symbol"] for r in doc["lossless_high_liq_mid_large_caps"]]
    mega_syms = [r["symbol"] for r in doc["tracks"]["mega_trend_mtf_unanimous"]]
    disarmed_syms = {r["symbol"] for r in doc["disarmed_candidates"]}

    assert "RETO" in landscape_syms
    assert "RETO_EXP" in landscape_syms
    assert "RETO" in mega_syms
    assert "RETO_EXP" in mega_syms
    assert "RETO" not in mid_large_syms
    assert "RETO_EXP" not in mid_large_syms
    assert set(mid_large_syms) == {"NVDA", "ANT"}
    assert disarmed_syms == {"SLGL", "MU"}

    by_sym = {r["symbol"]: r for r in doc["top_candidates"]}
    reto = by_sym["RETO"]
    assert reto["early_momentum_rocket"] is True
    assert reto["mtf_mega_trend"]["mega_trend_tier"] == "UNANIMOUS_5_OF_5_MEGA_TREND"
    assert reto["lossless_1000rpm_plan"]["ratchet_cadence_secs"] == 0.60
    assert reto["lossless_1000rpm_plan"]["exit_reserve_rpm"] == 100
    assert reto["lossless_1000rpm_plan"]["size_cap_policy"] == "TIER_3_ROCKET_QTY1_OR_CAPPED"
    assert reto["lossless_1000rpm_plan"]["unprotected_shares_count"] == 0
    assert "landscape_extreme_movers" in reto["list_memberships"]
    assert "mega_trend_mtf_unanimous" in reto["list_memberships"]
    assert "lossless_high_liq_mid_large_caps" not in reto["list_memberships"]

    nvda = by_sym["NVDA"]
    assert nvda["early_momentum_rocket"] is False
    assert nvda["lossless_1000rpm_plan"]["ratchet_cadence_secs"] == 0.75
    assert "lossless_high_liq_mid_large_caps" in nvda["list_memberships"]
    assert doc["top_candidates"][0]["symbol"] == "NVDA"


def test_scanner_sweep_preserves_reto_rocket_and_quarantines_wide_spread(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full-market sweep admits $6.30 RETO rocket into landscape & quarantines SLGL."""
    now_utc = datetime(2026, 10, 15, 14, 40, tzinfo=UTC)
    bars_start = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=25)

    def _make_bars(base_px: float, drift: float, vol: float) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                timestamp=bars_start + timedelta(minutes=idx),
                open=(px := base_px + idx * drift) - 0.03,
                high=px + 0.08,
                low=px - 0.05,
                close=px,
                volume=vol * (4.0 if idx == 24 else 1.0),
            )
            for idx in range(25)
        ]

    bars_by_sym = {
        "SPY": _make_bars(580.0, 0.05, 50_000.0),
        "QQQ": _make_bars(500.0, 0.06, 45_000.0),
        "SOXX": _make_bars(230.0, 0.04, 25_000.0),
        "RSP": _make_bars(175.0, 0.02, 15_000.0),
        "NVDA": _make_bars(138.0, 0.22, 120_000.0),
        "RETO": _make_bars(5.48, 0.034, 800_000.0),
        "SLGL": _make_bars(7.00, 0.05, 100_000.0),
    }

    def _snap(
        px: float, prev: float, dvol: float, bid: float, ask: float, pvol: float
    ) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=px),
            latest_quote=SimpleNamespace(timestamp=now_utc, bid_price=bid, ask_price=ask),
            daily_bar=SimpleNamespace(
                timestamp=now_utc,
                open=prev * 1.01,
                high=px + 0.1,
                low=prev,
                close=px,
                volume=dvol,
                vwap=px * 0.96,
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev, volume=pvol, timestamp=now_utc - timedelta(days=1)
            ),
        )

    snaps = {
        "SPY": _snap(581.2, 578.0, 15_000_000.0, 581.18, 581.22, 12_000_000.0),
        "QQQ": _snap(501.5, 498.0, 12_000_000.0, 501.48, 501.52, 10_000_000.0),
        "SOXX": _snap(231.0, 229.0, 2_000_000.0, 230.97, 231.03, 1_500_000.0),
        "RSP": _snap(175.5, 174.8, 1_500_000.0, 175.48, 175.52, 1_200_000.0),
        "NVDA": _snap(143.5, 137.0, 18_000_000.0, 143.48, 143.52, 8_000_000.0),
        "RETO": _snap(6.30, 5.48, 59_000_000.0, 6.298, 6.302, 400_000.0),
        "SLGL": _snap(8.20, 6.80, 2_500_000.0, 8.11, 8.29, 300_000.0),
    }

    class _FakeScreener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[SimpleNamespace(symbol="NVDA", price=143.5, percent_change=4.74)],
                losers=[],
            )

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(symbol="NVDA", volume=18_000_000.0, trade_count=50_000)
                ]
            )

    class _FakeData:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            data = {s: bars_by_sym[s] for s in req.symbol_or_symbols if s in bars_by_sym}
            return SimpleNamespace(data=data)

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _FakeTrading:
        def _asset(self, s: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=s,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in snaps]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return self._asset(str(sym).upper())

    monkeypatch.setattr(
        scanner,
        "load_historical_edge_bridge",
        lambda **_kw: (
            {
                "NVDA": {
                    "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                    "n_ignition_events": 30,
                    "n_reconcile_events": 10,
                    "ignition_1r_hit_rate": 0.60,
                    "ignition_stop_survival_rate": 0.85,
                },
                "RETO": {
                    "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
                    "n_ignition_events": 10,
                    "n_reconcile_events": 3,
                },
            },
            {"pit_safe": True},
        ),
    )

    out_movers = tmp_path / "live_whole_market_movers_manifest.json"
    sc = scanner.ExtremeMoverScanner(
        screener_client=_FakeScreener(),
        data_client=_FakeData(),
        trading_client=_FakeTrading(),
        pin_symbols=("NVDA",),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "universe_cache.json",
        split_cache_path=tmp_path / "split_cache.json",
        adv20_cache_path=tmp_path / "adv20_cache.json",
        multi_interval_manifest_path=tmp_path / "multi_interval.json",
    )
    doc = sc.scan(top_k=10, output_path=out_movers, now_utc=now_utc)
    gmr = doc["grand_market_ranking"]
    assert any(r["symbol"] == "RETO" for r in gmr["landscape_extreme_movers"])
    assert not any(r["symbol"] == "RETO" for r in gmr["lossless_high_liq_mid_large_caps"])
    assert any(r["symbol"] == "SLGL" for r in gmr["disarmed_candidates"])
    assert not any(r["symbol"] == "SLGL" for r in gmr["top_candidates"])
