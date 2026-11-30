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
            latest_trade=SimpleNamespace(price=px),
            latest_quote=SimpleNamespace(bid_price=px * 0.9995, ask_price=px * 1.0005),
            daily_bar=SimpleNamespace(open=px * 0.99, close=px, volume=dvol, vwap=px * 0.995),
            previous_daily_bar=SimpleNamespace(close=pc, volume=pvol),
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
