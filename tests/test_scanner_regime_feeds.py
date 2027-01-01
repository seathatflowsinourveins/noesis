"""Wave 9 causal tests: strong green-tape regime filter, flagship ETF coverage & multi-feed."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tier0_sota.live.scanner import (
    DEFAULT_PIN_SYMBOLS,
    FLAGSHIP_LIQUID_SYMBOLS,
    ExtremeMoverScanner,
    _compute_multifeed_conviction_fusion,
    _reconcile_causal_macro_regime,
    build_live_lane_preset_bundle,
    classify_symbol_liquidity_quality,
    compute_causal_multi_interval_indicators,
    compute_first_hint_unusual_volume_movers,
    compute_market_indicator_mtf_sync,
    evaluate_decisive_moment_and_quality,
    load_historical_edge_bridge,
)


def _bar(ts: datetime, o: float, h: float, lo: float, c: float, v: float) -> SimpleNamespace:
    return SimpleNamespace(timestamp=ts, open=o, high=h, low=lo, close=c, volume=v)


def test_strong_green_tape_regime_noise_filter_vs_pullback_and_moderate_band() -> None:
    """Strong green tape ignores -0.14% wiggle -> +1, fades < -0.50%, 0.25-0.75 keeps -0.10%."""
    base_kw: dict[str, Any] = dict(
        sess="PRE_MARKET",
        regime_ready=("SPY", "QQQ", "SOXX", "RSP"),
        regime_basis="all_4_benchmarks",
        spy_mv=2.08,
        qqq_mv=3.55,
        soxx_mv=7.34,
        rsp_daily_mv=1.45,
    )
    # 1. Strong green tape (+2.08% / +3.55% / +7.34%, VIXY -9.11%) with -0.14% wiggle -> +1.
    reg, sub, reason = _reconcile_causal_macro_regime(
        raw_intraday_regime=0,
        spy_daily_mv=2.08,
        qqq_daily_mv=3.55,
        soxx_daily_mv=7.34,
        spy_intraday_mv=-0.10,
        qqq_intraday_mv=-0.12,
        soxx_intraday_mv=-0.20,
        vix_proxy_daily_pct=-9.11,
        **base_kw,
    )
    assert reg == 1
    assert sub == "RISK_ON_EXPANSION"
    assert "Strong green tape confirmed" in reason

    # 2. Strong green tape with genuine intraday pullback (< -0.50%) -> NEUTRAL(0) gap fade.
    reg_fade, sub_fade, _ = _reconcile_causal_macro_regime(
        raw_intraday_regime=0,
        spy_daily_mv=2.08,
        qqq_daily_mv=3.55,
        soxx_daily_mv=7.34,
        spy_intraday_mv=-0.45,
        qqq_intraday_mv=-0.55,
        soxx_intraday_mv=-0.70,
        vix_proxy_daily_pct=-9.11,
        **base_kw,
    )
    assert reg_fade == 0
    assert sub_fade == "INTRADAY_GAP_FADE_IN_GREEN_TAPE"

    # 3. Moderate green tape (0.25 <= mean_daily < 0.75) preserves -0.10% intraday fade guard.
    reg_mod, sub_mod, _ = _reconcile_causal_macro_regime(
        raw_intraday_regime=0,
        sess="PRE_MARKET",
        regime_ready=("SPY", "QQQ", "SOXX"),
        regime_basis="core_3_spy_qqq_soxx",
        spy_mv=0.35,
        qqq_mv=0.50,
        soxx_mv=0.65,
        spy_daily_mv=0.35,
        qqq_daily_mv=0.50,
        soxx_daily_mv=0.65,
        rsp_daily_mv=0.40,
        spy_intraday_mv=-0.12,
        qqq_intraday_mv=-0.15,
        soxx_intraday_mv=-0.20,
        vix_proxy_daily_pct=-1.50,
    )
    assert reg_mod == 0
    assert sub_mod == "INTRADAY_GAP_FADE_IN_GREEN_TAPE"

    # 4. raw_intraday_regime == -1 always downgrades on green tape.
    reg_crash_down, sub_crash_down, _ = _reconcile_causal_macro_regime(
        raw_intraday_regime=-1,
        spy_daily_mv=2.08,
        qqq_daily_mv=3.55,
        soxx_daily_mv=7.34,
        spy_intraday_mv=-0.10,
        qqq_intraday_mv=-0.12,
        soxx_intraday_mv=-0.20,
        vix_proxy_daily_pct=-9.11,
        **base_kw,
    )
    assert reg_crash_down == 0
    assert sub_crash_down == "INTRADAY_GAP_FADE_IN_GREEN_TAPE"


def test_flagship_tqqq_preserved_against_microcaps_and_multifeed_fusion_is_pit_safe(
    tmp_path: Path,
) -> None:
    """+7.88% TQQQ never crowded out by 18 higher-move microcaps; 4-feed PIT fusion bounded."""
    now_utc = datetime(2026, 10, 15, 11, 30, 15, tzinfo=UTC)  # 07:30:15 ET PRE_MARKET
    last_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)
    start_ts = last_open - timedelta(minutes=19)

    def _mk_bars(start_px: float, end_px: float, vol_per_bar: float) -> list[SimpleNamespace]:
        out: list[SimpleNamespace] = []
        for i in range(20):
            px = start_px + (end_px - start_px) * (i / 19.0)
            out.append(
                _bar(
                    start_ts + timedelta(minutes=i),
                    px * 0.999,
                    px * 1.002,
                    px * 0.998,
                    px,
                    vol_per_bar,
                )
            )
        return out

    # 18 high-move small/mid caps (+14% .. +24%, price >= $10) that would otherwise crowd out TQQQ.
    micro_syms = [f"MCR{chr(65 + idx)}" for idx in range(18)]
    bars_map: dict[str, list[SimpleNamespace]] = {
        "SPY": _mk_bars(500.0, 502.5, 150_000.0),
        "QQQ": _mk_bars(420.0, 424.0, 180_000.0),
        "SOXX": _mk_bars(220.0, 224.0, 90_000.0),
        "TQQQ": _mk_bars(72.0, 75.5, 250_000.0),
        "NVDA": _mk_bars(135.0, 140.5, 200_000.0),
    }
    prev_closes: dict[str, float] = {
        "SPY": 495.0,
        "QQQ": 414.0,
        "SOXX": 212.0,
        "VIXY": 32.0,
        "TQQQ": 69.985,  # +7.88%
        "NVDA": 133.50,  # +5.24%
    }
    for idx, sym in enumerate(micro_syms):
        pc = 12.0 + idx * 0.5
        px = pc * (1.14 + idx * 0.005)
        bars_map[sym] = _mk_bars(px * 0.96, px, 180_000.0)
        prev_closes[sym] = pc

    snaps: dict[str, SimpleNamespace] = {}
    for sym, pc in prev_closes.items():
        px = 29.08 if sym == "VIXY" else float(bars_map[sym][-1].close)
        dvol = 120_000.0 if sym == "VIXY" else sum(float(b.volume) for b in bars_map[sym])
        pvol = 1_500_000.0 if sym in ("TQQQ", "NVDA") else 600_000.0
        snaps[sym] = SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=px),
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=px * 0.9995, ask_price=px * 1.0005
            ),
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=px * 0.99, close=px, volume=dvol, vwap=px * 0.995
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=1), close=pc, volume=pvol
            ),
        )

    class _Trading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            all_syms = (*micro_syms, "TQQQ", "NVDA", "SPY", "QQQ", "SOXX", "VIXY")
            return [SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ") for s in all_syms]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
            )

        def get_option_contracts(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(option_contracts=[])

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return {s: snaps[s] for s in syms if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            if "Day" in str(getattr(req, "timeframe", "")):
                return SimpleNamespace(data={})
            return SimpleNamespace(data={s: bars_map[s] for s in syms if s in bars_map})

        def get_stock_trades(self, req: Any) -> SimpleNamespace:
            sym = str(getattr(req, "symbol_or_symbols", ""))
            if sym == "TQQQ":
                return SimpleNamespace(
                    data={
                        "TQQQ": [
                            SimpleNamespace(
                                symbol="TQQQ", price=75.5, size=25_000, exchange="D", conditions=[]
                            ),
                            SimpleNamespace(
                                symbol="TQQQ",
                                price=75.5,
                                size=25_000,
                                exchange="Q",
                                conditions=["F"],
                            ),
                        ]
                    }
                )
            return SimpleNamespace(data={})

    class _News:
        def get_news(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                news=[
                    SimpleNamespace(
                        symbols=["TQQQ", "NVDA"],
                        created_at=now_utc - timedelta(minutes=25),
                        headline="Semiconductor and Nasdaq leadership surges",
                    )
                ]
            )

    sec_filings: dict[str, list[dict[str, Any]]] = {
        "NVDA": [
            {
                "symbol": "NVDA",
                "form": "8-K",
                "filed": "2026-10-15",
                "accepted_at_utc": "2026-10-15T10:30:00Z",
                "items": "2.02",
                "title": "Past causal 8-K",
            }
        ],
        "TQQQ": [
            {
                "symbol": "TQQQ",
                "form": "8-K",
                "filed": "2026-10-15",
                "accepted_at_utc": "2026-10-15T12:00:00Z",  # FUTURE vs 11:30:15Z -> exclude!
                "items": "2.02",
                "title": "Future 8-K",
            }
        ],
    }

    assert "TQQQ" in FLAGSHIP_LIQUID_SYMBOLS
    scanner = ExtremeMoverScanner(
        screener_client=None,
        data_client=_Data(),
        trading_client=_Trading(),
        news_client=_News(),
        pin_symbols=(),  # Prove flagship preservation even with empty pin_symbols!
        enable_sec_pit_catalysts=True,
        sec_offline_filings=sec_filings,
        sec_allow_network=False,
        universe_cache_path=tmp_path / "nms_flagship.json",
    )
    doc = scanner.scan(top_k=10, now_utc=now_utc)
    assert len(doc["entries"]) == 10
    assert len(DEFAULT_PIN_SYMBOLS) >= 4
    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert "TQQQ" in by_sym
    assert "NVDA" in by_sym
    assert by_sym["TQQQ"]["liquidity_tier"] == "FLAGSHIP_LIQUID"
    assert by_sym["TQQQ"]["is_flagship_liquid"] is True
    assert by_sym["TQQQ"]["multifeed_conviction_boost"] > 0.0
    assert by_sym["TQQQ"]["score"] == pytest.approx(
        by_sym["TQQQ"]["base_score"] + by_sym["TQQQ"]["multifeed_conviction_boost"]
    )
    tqqq_mf = by_sym["TQQQ"]["multifeed_signals_summary"]
    assert tqqq_mf["pit_safe"] is True
    assert tqqq_mf["sec_edgar_pit"]["active"] is False  # future 12:00Z excluded!
    assert tqqq_mf["alpaca_news_fiscal_ai"]["active"] is True
    assert tqqq_mf["finra_trf"]["active"] is True
    assert "MultiFeed(+" in by_sym["TQQQ"]["ranking_reason"]

    nvda_mf = by_sym["NVDA"]["multifeed_signals_summary"]
    assert nvda_mf["sec_edgar_pit"]["active"] is True  # past 10:30Z included!
    assert nvda_mf["alpaca_news_fiscal_ai"]["active"] is True

    bundle = build_live_lane_preset_bundle(doc)
    b_tqqq = next(r for r in bundle["top_potential_symbols"] if r["symbol"] == "TQQQ")
    assert b_tqqq["multifeed_conviction_boost"] == by_sym["TQQQ"]["multifeed_conviction_boost"]
    assert b_tqqq["multifeed_signals_summary"]["feeds_confirming_count"] >= 2

    # Direct boundedness check on _compute_multifeed_conviction_fusion.
    max_boost, max_mf = _compute_multifeed_conviction_fusion(
        {
            "darkpool_trf_ratio": 1.0,
            "trf_block_ratio": 1.0,
            "lit_iso_sweep_ratio": 1.0,
            "uoa_active": True,
            "uoa_vol_oi_ratio": 50.0,
            "net_dealer_gex_usd": 50_000_000.0,
            "catalyst_news_24h_count": 20,
            "sec_catalyst_score": 10.0,
        }
    )
    assert max_boost == 25.0
    assert max_mf["feeds_confirming_count"] == 4


def _make_1m_series(
    start_utc: datetime,
    closes: list[float],
    *,
    vol: float = 25_000.0,
) -> list[SimpleNamespace]:
    bars: list[SimpleNamespace] = []
    prev = closes[0]
    for idx, px in enumerate(closes):
        ts = start_utc + timedelta(minutes=idx)
        o = prev
        hi = max(o, px) * 1.001
        lo = min(o, px) * 0.999
        bars.append(_bar(ts, o, hi, lo, px, vol))
        prev = px
    return bars


def test_causal_multi_interval_resampling_and_pit_zero_leak() -> None:
    """1m/5m/15m/1h/1D MTF computation strictly ignores bars after cutoff_utc."""
    t0 = datetime(2026, 10, 15, 13, 30, tzinfo=UTC)
    up_closes = [100.0 + i * 0.12 for i in range(100)]  # t0 .. t0+99m (steady uptrend)
    cutoff = t0 + timedelta(minutes=99)
    causal_bars = _make_1m_series(t0, up_closes)
    # Inject extreme future crash bars after cutoff -> must be completely ignored.
    future_crash = _make_1m_series(
        cutoff + timedelta(minutes=1),
        [50.0 - i * 1.0 for i in range(20)],
        vol=999_999.0,
    )

    per_clean, sum_clean = compute_causal_multi_interval_indicators(
        causal_bars,
        cutoff_utc=cutoff,
        daily_change_pct=11.8,
        prev_close=100.0,
    )
    per_leaked, sum_leaked = compute_causal_multi_interval_indicators(
        [*causal_bars, *future_crash],
        cutoff_utc=cutoff,
        daily_change_pct=11.8,
        prev_close=100.0,
    )

    assert per_clean == per_leaked
    assert sum_clean == sum_leaked
    assert set(per_clean) == {"1m", "5m", "15m", "1h", "1D"}
    for iv, stats in per_clean.items():
        assert stats["bars"] >= 1, iv
        assert stats["vote"] in (-1, 0, 1)
        assert stats["vwap"] > 0.0
        assert stats["avwap"] > 0.0
        assert stats["ema_fast"] is not None
        assert stats["ema_slow"] is not None
    assert sum_clean["intervals_aligned_long"] >= 4
    assert sum_clean["recommended_side"] == "LONG"
    assert sum_clean["mtf_alignment_score"] > 70.0


def test_market_indicator_mtf_sync_states_including_pullback_dip() -> None:
    """Benchmark MTF matrix detects STRONG_LONG, PULLBACK_LONG_DIP, BOUNCE_SHORT_FADE, SHORT."""
    t0 = datetime(2026, 10, 15, 13, 30, tzinfo=UTC)
    cutoff = t0 + timedelta(minutes=99)

    # 1. Strong uptrend on all intervals + negative VIXY -> STRONG_LONG.
    bull_closes = [100.0 + i * 0.08 for i in range(100)]
    bull_map = {bm: _make_1m_series(t0, bull_closes) for bm in ("SPY", "QQQ", "SOXX", "RSP")}
    strong_long = compute_market_indicator_mtf_sync(
        bull_map,
        cutoff_utc=cutoff,
        daily_pcts={"SPY": 1.6, "QQQ": 2.4, "SOXX": 4.1, "RSP": 1.1},
        prev_closes={bm: 100.0 for bm in ("SPY", "QQQ", "SOXX", "RSP")},
        vix_proxy_daily_pct=-7.5,
    )
    assert strong_long["mtf_sync_state"] == "STRONG_LONG"
    assert strong_long["long_bias_score"] > strong_long["short_bias_score"]
    assert strong_long["per_interval"]["1D"]["consensus_vote"] == 1
    assert strong_long["per_interval"]["1m"]["consensus_vote"] == 1

    # 2. Green 1D/1h/15m with shallow last-few-minute 1m pullback -> PULLBACK_LONG_DIP.
    dip_closes = [100.0 + i * 0.09 for i in range(96)] + [108.1, 107.8, 107.5, 107.2]
    dip_map = {bm: _make_1m_series(t0, dip_closes) for bm in ("SPY", "QQQ", "SOXX", "RSP")}
    dip_sync = compute_market_indicator_mtf_sync(
        dip_map,
        cutoff_utc=cutoff,
        daily_pcts={"SPY": 1.8, "QQQ": 2.9, "SOXX": 4.8, "RSP": 1.0},
        prev_closes={bm: 100.0 for bm in ("SPY", "QQQ", "SOXX", "RSP")},
        vix_proxy_daily_pct=-4.2,
    )
    assert dip_sync["per_interval"]["1D"]["consensus_vote"] == 1
    assert dip_sync["per_interval"]["1h"]["consensus_vote"] == 1
    assert dip_sync["per_interval"]["1m"]["consensus_vote"] == -1
    assert dip_sync["mtf_sync_state"] == "PULLBACK_LONG_DIP"

    # 3. Strong downtrend + VIXY surge -> STRONG_SHORT.
    bear_closes = [100.0 - i * 0.08 for i in range(100)]
    bear_map = {bm: _make_1m_series(t0, bear_closes) for bm in ("SPY", "QQQ", "SOXX", "RSP")}
    strong_short = compute_market_indicator_mtf_sync(
        bear_map,
        cutoff_utc=cutoff,
        daily_pcts={"SPY": -1.9, "QQQ": -2.7, "SOXX": -4.2, "RSP": -1.3},
        prev_closes={bm: 100.0 for bm in ("SPY", "QQQ", "SOXX", "RSP")},
        vix_proxy_daily_pct=8.4,
    )
    assert strong_short["mtf_sync_state"] == "STRONG_SHORT"
    assert strong_short["short_bias_score"] > strong_short["long_bias_score"]

    # 4. Red 1D/1h/15m with tiny 1m bounce -> BOUNCE_SHORT_FADE.
    bounce_closes = [100.0 - i * 0.09 for i in range(96)] + [91.9, 92.2, 92.5, 92.8]
    bounce_map = {bm: _make_1m_series(t0, bounce_closes) for bm in ("SPY", "QQQ", "SOXX", "RSP")}
    bounce_sync = compute_market_indicator_mtf_sync(
        bounce_map,
        cutoff_utc=cutoff,
        daily_pcts={"SPY": -1.7, "QQQ": -2.5, "SOXX": -3.9, "RSP": -1.0},
        prev_closes={bm: 100.0 for bm in ("SPY", "QQQ", "SOXX", "RSP")},
        vix_proxy_daily_pct=5.0,
    )
    assert bounce_sync["mtf_sync_state"] == "BOUNCE_SHORT_FADE"


def test_historical_edge_bridge_pit_and_decision_manifest_e2e(tmp_path: Path) -> None:
    """Scanner joins PIT pre-wall parquet+calibration & writes MTF decision manifest."""
    import json

    import polars as pl

    pq_path = tmp_path / "persymbol_unified_summary.parquet"
    pl.DataFrame(
        {
            "symbol": ["NVDA", "TQQQ", "LEAK_POSTWALL"],
            "category": ["EP_MOMENTUM_BURST", "LARGE_CAP_LIQUID", "EP_MOMENTUM_BURST"],
            "sim_prewall_only": [True, True, False],
            "sim_nautilus_60d_win_rate": [0.64, 0.58, 0.99],
            "sim_nautilus_60d_profit_factor": [2.15, 1.65, 9.9],
            "sim_trades_count": [24, 12, 40],  # Item 785: >= 8 trades for PROVEN tier
            "rth_min_trailing_pct": [0.05, 0.0075, 0.015],  # NVDA 0.05 -> clamped to 0.02
        }
    ).write_parquet(pq_path)

    cal_path = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    cal_path.write_text(
        json.dumps(
            {
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "per_symbol_min_trailing_pct": {"TQQQ": 0.0065, "NVDA": 0.05},  # >2% ignored
                "per_symbol_indicator_interval_profiles": {
                    "TQQQ": {"category": "EXTREME_FLAGSHIP"}
                },
            }
        ),
        encoding="utf-8",
    )

    by_hist, prov = load_historical_edge_bridge(
        parquet_path=pq_path,
        calibration_manifest_path=cal_path,
    )
    assert prov["pit_safe"] is True
    assert prov["prewall_cutoff_iso"] == "2026-10-15"
    assert "LEAK_POSTWALL" not in by_hist
    assert by_hist["TQQQ"]["calibrated_min_trailing_pct"] == pytest.approx(0.0065)
    assert by_hist["NVDA"]["calibrated_min_trailing_pct"] == pytest.approx(0.02)
    assert by_hist["NVDA"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert by_hist["NVDA"]["historical_sharpe"] is not None

    # Also verify a post-wall calibration manifest date (> 2026-10-15) is rejected safely.
    bad_cal_path = tmp_path / "postwall_cal.json"
    bad_cal_path.write_text(
        json.dumps(
            {"prewall_cutoff_iso": "2026-10-20", "per_symbol_min_trailing_pct": {"NVDA": 0.01}}
        ),
        encoding="utf-8",
    )
    _, bad_prov = load_historical_edge_bridge(
        parquet_path=pq_path, calibration_manifest_path=bad_cal_path
    )
    assert bad_prov["calibration_loaded"] is False

    # Run ExtremeMoverScanner.scan() end-to-end on the first post-wall trading day (2026-10-16)
    # because bare-date `prewall_cutoff_iso="2026-10-15"` without intraday close timestamps cannot
    # be consumed intraday on 2026-10-15 itself without same-day lookahead.
    now_utc = datetime(2026, 10, 16, 15, 10, 15, tzinfo=UTC)
    start_ts = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=80)
    closes_up = [100.0 + i * 0.10 for i in range(80)]
    bars_map: dict[str, list[Any]] = {}
    snaps: dict[str, Any] = {}
    for sym, pc, px in (
        ("SPY", 580.0, 588.0),
        ("QQQ", 495.0, 507.0),
        ("SOXX", 220.0, 231.0),
        ("RSP", 180.0, 182.0),
        ("VIXY", 25.0, 23.0),
        ("TQQQ", 70.0, 76.5),
        ("NVDA", 125.0, 134.0),
    ):
        scale = px / closes_up[-1]
        bars_map[sym] = _make_1m_series(start_ts, [c * scale for c in closes_up], vol=80_000.0)
        snaps[sym] = SimpleNamespace(
            latest_trade=SimpleNamespace(price=px, size=100, timestamp=now_utc),
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=px * 0.9995, ask_price=px * 1.0005
            ),
            minute_bar=bars_map[sym][-1],
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=px * 0.96, close=px, volume=15_000_000, vwap=px * 0.985
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=1), close=pc, volume=6_000_000
            ),
        )

    class _Trading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ") for s in snaps]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
            )

        def get_option_contracts(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(option_contracts=[])

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return {s: snaps[s] for s in syms if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            if "Day" in str(getattr(req, "timeframe", "")):
                return SimpleNamespace(data={})
            return SimpleNamespace(data={s: bars_map[s] for s in syms if s in bars_map})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    scanner = ExtremeMoverScanner(
        screener_client=None,
        data_client=_Data(),
        trading_client=_Trading(),
        calibration_manifest_path=cal_path,
        persymbol_summary_parquet_path=pq_path,
        universe_cache_path=tmp_path / "universe_cache.json",
        enable_sec_pit_catalysts=False,
    )
    out_movers = tmp_path / "whole_market_movers_latest.json"
    doc = scanner.scan(top_k=5, now_utc=now_utc, output_path=out_movers)
    decision_path = tmp_path / "multi_interval_sota_decision_manifest.json"
    assert out_movers.is_file()
    assert decision_path.is_file()
    decision_doc = json.loads(decision_path.read_text(encoding="utf-8"))
    assert decision_doc["schema_version"] == "tier0.multi-interval-sota-decision.v1"
    assert decision_doc["paper_only"] is True
    assert decision_doc["live_execution_enabled"] is False
    assert decision_doc["market_indicator_mtf_sync"]["mtf_sync_state"] == "STRONG_LONG"
    assert decision_doc["historical_manifest_provenance"]["prewall_cutoff_iso"] == "2026-10-15"
    assert "TQQQ" in decision_doc["symbol_mtf_decisions"]
    tqqq_dec = decision_doc["symbol_mtf_decisions"]["TQQQ"]
    assert "1m" in tqqq_dec["intervals"]
    assert "1D" in tqqq_dec["intervals"]
    assert tqqq_dec["mtf_alignment_score"] > 70.0
    assert tqqq_dec["mtf_sync_state"] == "STRONG_LONG"
    assert tqqq_dec["recommended_side"] == "LONG"
    assert tqqq_dec["intervals_aligned_long"] >= 4
    assert tqqq_dec["intervals_aligned_short"] == 0
    assert tqqq_dec["per_interval_votes"]["1D"] == 1
    assert tqqq_dec["mtf_summary"]["mtf_alignment_score"] == tqqq_dec["mtf_alignment_score"]

    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert by_sym["NVDA"]["mtf_summary"]["mtf_sync_state"] == "STRONG_LONG"
    assert by_sym["NVDA"]["mtf_summary"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert by_sym["NVDA"]["historical_context"]["calibrated_min_trailing_pct"] == pytest.approx(
        0.02
    )
    assert "first_hint_unusual_volume_movers" in doc
    assert "unusual_volume_anomalies" in doc
    assert doc["first_hint_summary"]["mtf_sync_state"] == "STRONG_LONG"

    bundle = build_live_lane_preset_bundle(doc)
    assert bundle["market_indicator_mtf_sync"]["mtf_sync_state"] == "STRONG_LONG"
    b_nvda = next(r for r in bundle["top_potential_symbols"] if r["symbol"] == "NVDA")
    assert b_nvda["mtf_summary"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert b_nvda["historical_context"]["historical_profit_factor"] == pytest.approx(2.15)

    # Confirm PIT fail-closed guard is NOT weakened: on 2026-10-15 intraday (same day as bare-date
    # prewall_cutoff_iso without intraday bar-close provenance), positive edge tier is stripped.
    same_day_utc = datetime(2026, 10, 15, 15, 10, 15, tzinfo=UTC)
    same_day_start = same_day_utc.replace(second=0, microsecond=0) - timedelta(minutes=80)
    for sym, pc, px in (
        ("SPY", 580.0, 588.0),
        ("QQQ", 495.0, 507.0),
        ("SOXX", 220.0, 231.0),
        ("RSP", 180.0, 182.0),
        ("VIXY", 25.0, 23.0),
        ("TQQQ", 70.0, 76.5),
        ("NVDA", 125.0, 134.0),
    ):
        scale = px / closes_up[-1]
        bars_map[sym] = _make_1m_series(
            same_day_start, [c * scale for c in closes_up], vol=80_000.0
        )
        snaps[sym] = SimpleNamespace(
            latest_trade=SimpleNamespace(price=px, size=100, timestamp=same_day_utc),
            latest_quote=SimpleNamespace(
                timestamp=same_day_utc, bid_price=px * 0.9995, ask_price=px * 1.0005
            ),
            minute_bar=bars_map[sym][-1],
            daily_bar=SimpleNamespace(
                timestamp=same_day_utc, open=px * 0.96, close=px, volume=15_000_000, vwap=px * 0.985
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=same_day_utc - timedelta(days=1), close=pc, volume=6_000_000
            ),
        )
    same_day_doc = scanner.scan(
        top_k=5,
        now_utc=same_day_utc,
        output_path=tmp_path / "whole_market_movers_same_day.json",
    )
    by_sym_same_day = {e["symbol"]: e for e in same_day_doc["entries"]}
    assert by_sym_same_day["NVDA"]["mtf_summary"]["historical_edge_tier"] == "UNMAPPED"


def test_first_hint_unusual_volume_movers_filters_parabolic_and_microcaps() -> None:
    """First-Hint isolates pre-parabolic 0.8..8.0% liquid tight-spread UV ignition."""
    candidates = [
        {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "last_price": 135.0,
            "daily_change_pct": 3.4,
            "dollar_vol": 220_000_000.0,
            "spread_bps": 6.5,
            "tod_rvol": 3.1,
            "darkpool_trf_ratio": 0.52,
            "vwap_dist_pct": 1.2,
            "sec_catalyst_score": 6.0,
            "mtf_summary": {"mtf_alignment_score": 82.0, "mtf_sync_state": "STRONG_LONG"},
            "historical_context": {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "historical_sharpe": 1.9,
            },
        },
        {
            "symbol": "AMD",
            "exchange": "NASDAQ",
            "last_price": 148.0,
            "daily_change_pct": -2.2,
            "dollar_vol": 95_000_000.0,
            "spread_bps": 8.0,
            "tod_rvol": 1.4,
            "vol_buildup_ratio": 2.1,
            "hidden_volume_ratio": 1.9,
        },
        # Parabolic microcap -> must NOT enter first_hint_unusual_volume_movers!
        {
            "symbol": "AEHL",
            "exchange": "NASDAQ",
            "last_price": 4.2,
            "daily_change_pct": 180.0,
            "dollar_vol": 30_000_000.0,
            "spread_bps": 119.0,
            "tod_rvol": 18.0,
        },
        # Too wide (>35 bps), too flat (<0.8%), or illiquid (<$5M) -> rejected.
        {
            "symbol": "WIDE",
            "last_price": 22.0,
            "daily_change_pct": 3.0,
            "dollar_vol": 12_000_000.0,
            "spread_bps": 42.0,
            "tod_rvol": 3.5,
        },
        {
            "symbol": "FLAT",
            "last_price": 25.0,
            "daily_change_pct": 0.3,
            "dollar_vol": 15_000_000.0,
            "spread_bps": 5.0,
            "tod_rvol": 4.0,
        },
        {
            "symbol": "THIN",
            "last_price": 18.0,
            "daily_change_pct": 2.5,
            "dollar_vol": 2_000_000.0,
            "spread_bps": 10.0,
            "tod_rvol": 4.5,
        },
        # Unconfirmed TRF noise (low move <1.5% and low ToD-RVOL <1.5) -> Option A drops it.
        {
            "symbol": "TRFNOISE",
            "last_price": 45.0,
            "daily_change_pct": 0.9,
            "dollar_vol": 15_000_000.0,
            "spread_bps": 8.0,
            "tod_rvol": 1.1,
            "darkpool_trf_ratio": 0.55,
        },
    ]
    fh, anoms, summary = compute_first_hint_unusual_volume_movers(
        candidates,
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
    )
    fh_syms = [r["symbol"] for r in fh]
    assert fh_syms == ["NVDA", "AMD"]
    assert fh[0]["tv_symbol"] == "NASDAQ:NVDA"
    assert fh[0]["stage"] == "FIRST_HINT_UNUSUAL_VOLUME"
    assert "tod_rvol>=2.5" in fh[0]["ignition_triggers"]
    assert "darkpool_trf>=0.45" in fh[0]["ignition_triggers"]
    assert fh[1]["side"] == "SELL"
    assert summary["first_hint_count"] == 2
    assert summary["prewall_calibration_option"] == "Option_A_prewall_20261015"
    assert summary["top_symbol"] == "NVDA"
    # Counter-regime AMD (SELL vs STRONG_LONG without reversal climax) is explicitly disarmed.
    assert summary["disarmed_false_alarms_count"] == 1
    assert fh[0]["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert fh[0]["decisive_confidence_score"] >= 70.0
    assert fh[0]["confidence_tier"] in {"DECISIVE_TIER_S", "CONFIDENT_TIER_A"}
    assert fh[0]["recommended_cash_alloc_pct"] > 0.0
    assert fh[1]["disarm_reasons"]
    assert any(a["symbol"] == "AEHL" and a["pre_parabolic"] is False for a in anoms)
    assert all(r["symbol"] not in {"AEHL", "WIDE", "FLAT", "THIN", "TRFNOISE"} for r in fh)


def test_decisive_moment_quality_tiers_and_disarm_matrix() -> None:
    """Quality-tier sizing stays decoupled from catalyst RVOL ranking while disarming noise."""
    assert classify_symbol_liquidity_quality(
        {"symbol": "NVDA", "last_price": 135.0, "dollar_vol": 200_000_000.0, "spread_bps": 4.0}
    ) == ("TIER_1_MEGA_FLAGSHIP_LIQUID", 1.0, False)
    assert classify_symbol_liquidity_quality(
        {"symbol": "CRWD", "last_price": 300.0, "dollar_vol": 35_000_000.0, "spread_bps": 12.0}
    ) == ("TIER_2_MID_INSTITUTIONAL_LIQUID", 0.65, False)
    assert classify_symbol_liquidity_quality(
        {"symbol": "SMCP", "last_price": 14.0, "dollar_vol": 8_000_000.0, "spread_bps": 28.0}
    ) == ("TIER_3_SMALL_CAP_OR_WIDE_SPREAD", 0.15, True)
    # ADR-0039: tier 2 from 10 dollars and 15 million a day, tier 1 from 20 dollars and 100 million.
    for price, dollar_vol, tier in (
        (9.99, 15e6, "TIER_3"),
        (10.0, 14.9e6, "TIER_3"),
        (10.0, 15e6, "TIER_2"),
        (19.99, 100e6, "TIER_2"),
        (20.0, 99e6, "TIER_2"),
        (20.0, 100e6, "TIER_1"),
    ):
        row = {"symbol": "SYNTH", "last_price": price, "dollar_vol": dollar_vol, "spread_bps": 8.0}
        assert classify_symbol_liquidity_quality(row)[0].startswith(tier), row

    nvda_dec = evaluate_decisive_moment_and_quality(
        {
            "symbol": "NVDA",
            "side": "BUY",
            "last_price": 135.0,
            "daily_change_pct": 4.2,
            "tod_rvol": 4.8,
            "dollar_vol": 450_000_000.0,
            "spread_bps": 4.0,
            "darkpool_trf_ratio": 0.50,
            "vwap_dist_pct": 1.2,
            "technical_alignment_score": 85.0,
            "mtf_summary": {
                "intervals_aligned_long": 5,
                "mtf_alignment_score": 92.0,
            },
        }
    )
    assert nvda_dec["confidence_tier"] == "DECISIVE_TIER_S"
    assert nvda_dec["decisive_confidence_score"] >= 85.0
    assert nvda_dec["recommended_cash_alloc_pct"] == 20.0
    assert nvda_dec["decisive_setup_mode"] == "MTF_CONFIDENT_MOVER_LONG"
    assert nvda_dec["disarm_reasons"] == []

    # Low-RVOL drift on Tier-1 must still disarm so Recall@Top15 isn't displaced by mega-cap drift.
    nvda_drift = evaluate_decisive_moment_and_quality(
        {
            "symbol": "NVDA",
            "side": "BUY",
            "last_price": 135.0,
            "daily_change_pct": 0.9,
            "tod_rvol": 1.1,
            "dollar_vol": 300_000_000.0,
            "spread_bps": 4.0,
            "mtf_summary": {"intervals_aligned_long": 2, "mtf_alignment_score": 45.0},
        }
    )
    assert nvda_drift["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert nvda_drift["decisive_confidence_score"] < 65.0
    assert nvda_drift["recommended_cash_alloc_pct"] == 0.0
    assert nvda_drift["disarm_reasons"]

    # Wide spread (>35 bps) or negative pre-wall edge disarms cleanly.
    wide_disarm = evaluate_decisive_moment_and_quality(
        {
            "symbol": "MU",
            "side": "BUY",
            "last_price": 100.0,
            "daily_change_pct": 4.0,
            "tod_rvol": 4.0,
            "dollar_vol": 60_000_000.0,
            "spread_bps": 45.0,
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        }
    )
    assert wide_disarm["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert any("WIDE_SPREAD_NOISE" in r for r in wide_disarm["disarm_reasons"])
    assert "NEGATIVE_PREWALL_EDGE" in wide_disarm["disarm_reasons"]

    # Peak climax reverse inflection classifies as MTF_DECISIVE_REVERSE_SHORT.
    rev_short = evaluate_decisive_moment_and_quality(
        {
            "symbol": "AMD",
            "side": "SELL",
            "last_price": 150.0,
            "daily_change_pct": -4.0,
            "tod_rvol": 4.2,
            "dollar_vol": 180_000_000.0,
            "spread_bps": 6.0,
            "potential_category": "PARABOLIC_PEAK_REVERSAL",
            "mtf_summary": {"intervals_aligned_short": 4, "mtf_alignment_score": 15.0},
        }
    )
    assert rev_short["decisive_setup_mode"] == "MTF_DECISIVE_REVERSE_SHORT"
    assert rev_short["decisive_confidence_score"] >= 70.0
    assert rev_short["recommended_cash_alloc_pct"] in {10.0, 12.0, 20.0}

    # Exact 0.0 mtf_alignment_score is 5/5 bearish (must NOT be treated as falsy -> 50.0).
    bear_zero = evaluate_decisive_moment_and_quality(
        {
            "symbol": "NVDA",
            "side": "SELL",
            "last_price": 130.0,
            "daily_change_pct": -4.5,
            "tod_rvol": 4.8,
            "dollar_vol": 400_000_000.0,
            "spread_bps": 4.0,
            "darkpool_trf_ratio": 0.48,
            "vwap_dist_pct": -1.2,
            "mtf_summary": {
                "intervals_aligned_short": 5,
                "mtf_alignment_score": 0.0,
                "mtf_sync_state": "STRONG_SHORT",
            },
        }
    )
    assert bear_zero["confidence_tier"] == "DECISIVE_TIER_S"
    assert bear_zero["decisive_confidence_score"] >= 85.0

    # compute_first_hint_unusual_volume_movers forwards reversal & adverse flags cleanly.
    fh_rev, _, _ = compute_first_hint_unusual_volume_movers(
        [
            {
                "symbol": "AMD",
                "exchange": "NASDAQ",
                "last_price": 150.0,
                "daily_change_pct": -4.0,
                "dollar_vol": 180_000_000.0,
                "spread_bps": 6.0,
                "tod_rvol": 4.2,
                "peak_confirmed": True,
                "potential_category": "PARABOLIC_PEAK_REVERSAL",
                "mtf_summary": {"intervals_aligned_short": 4, "mtf_alignment_score": 0.0},
            }
        ],
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
    )
    assert len(fh_rev) == 1
    assert fh_rev[0]["decisive_setup_mode"] == "MTF_DECISIVE_REVERSE_SHORT"
    assert fh_rev[0]["disarm_reasons"] == []
