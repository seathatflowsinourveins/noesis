"""Tests for ADR-0035 General Research -> Trading Conviction Ranking & Two-Stage Auto-Leverage."""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Iterable
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from tests.fixed_horizon_l1_fixtures import fixed_horizon_l1_receipt

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import research as res_mod
from tier0_sota import risk as rk
from tier0_sota.live.scanner import blend_scanner_entries_with_conviction
from tier0_sota.tv.tickets import ARCHETYPE_TO_POTENTIAL_CATEGORY, build_tv_watchlist_sync_payload

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PREWALL_NS = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000  # 2026-10-15T22:59:59.999999999Z
POSTWALL_NS = int(datetime(2026, 10, 16, 0, 0, 1, tzinfo=UTC).timestamp()) * 1_000_000_000


def _make_signal(**overrides: object) -> conv.ConvictionSignalInput:
    base: dict[str, object] = {
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "as_of_ns": PREWALL_NS,
        "sec_accepted_ns": PREWALL_NS - 600_000_000_000,
        "prewall_cutoff_date": "2026-10-15",
        "enforce_prewall": True,
        "research_conviction_score": Decimal("88.00"),
        "thesis_horizon": "LONG_TERM_COMPOUNDER",
        "side": "LONG",
        "realized_vol_annual": Decimal("0.35"),
        "target_vol_annual": Decimal("0.30"),
        "macro_regime": 1,
        "crash_detected": False,
        "etb_available": True,
        "session": "RTH",
        "natr_pct": Decimal("0.015"),
        "entry_price": Decimal("125.00"),
        "equity_usd": Decimal("100000"),
        "hold_days_estimate": 5,
    }
    base.update(overrides)
    return conv.ConvictionSignalInput.model_validate(base)


def test_risk_kernel_immutability_sha256_preserved() -> None:
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert conv.RISK_KERNEL_SHA256 == EXPECTED_RISK_SHA256


def test_pit_rejection_sec_lookahead_and_postwall() -> None:
    # SEC filing accepted AFTER as_of_ns must fail closed
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        _make_signal(sec_accepted_ns=PREWALL_NS + 1)

    # Post-wall as_of_ns (> 2026-10-15) must fail closed
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        _make_signal(as_of_ns=POSTWALL_NS, sec_accepted_ns=PREWALL_NS)

    # Post-wall cutoff string (> 2026-10-15) must fail closed
    with pytest.raises(ValueError, match="Post-wall prewall_cutoff_date refused"):
        _make_signal(prewall_cutoff_date="2026-10-16")

    # Safety invariants fail closed
    with pytest.raises(ValueError, match="unprotected_shares_count"):
        _make_signal(unprotected_shares_count=1)
    with pytest.raises(ValueError, match="live_execution_enabled"):
        _make_signal(live_execution_enabled=True)
    with pytest.raises(ValueError, match="paper_only"):
        _make_signal(paper_only=False)


def test_active_conviction_ranking_and_tv_watchlist_sync() -> None:
    assert "LONG_TERM_CONVICTION_LEADER" in disc.POTENTIAL_CATEGORIES
    assert "CONVICTION_LEVERAGED_ENTRY" in disc.POTENTIAL_CATEGORIES
    assert (
        ARCHETYPE_TO_POTENTIAL_CATEGORY["LONG_TERM_CONVICTION_LEADER"]
        == "LONG_TERM_CONVICTION_LEADER"
    )
    assert (
        ARCHETYPE_TO_POTENTIAL_CATEGORY["CONVICTION_LEVERAGED_ENTRY"]
        == "CONVICTION_LEVERAGED_ENTRY"
    )
    assert "LONG_TERM_CONVICTION_LEADER" in eng._ARCHETYPE_TRAIL_MULTS
    assert "CONVICTION_LEVERAGED_ENTRY" in eng._ARCHETYPE_TRAIL_MULTS

    signals = [
        _make_signal(
            symbol="NVDA",
            exchange="NASDAQ",
            research_conviction_score=Decimal("92.00"),
            entry_price=Decimal("130.00"),
        ),
        _make_signal(
            symbol="MSFT",
            exchange="NASDAQ",
            research_conviction_score=Decimal("84.00"),
            realized_vol_annual=Decimal("0.32"),
            target_vol_annual=Decimal("0.30"),
            entry_price=Decimal("410.00"),
        ),
    ]
    scanner_entries = [
        {"symbol": "NVDA", "exchange": "NASDAQ", "score": 68.5, "last_price": 130.0},
        {"symbol": "MSFT", "exchange": "NASDAQ", "score": 45.0, "last_price": 410.0},
    ]

    blended_out = blend_scanner_entries_with_conviction(scanner_entries, signals)
    rank_doc = conv.ConvictionUniverseRankV1.model_validate(blended_out["conviction_universe_rank"])
    assert rank_doc.schema_version == "tier0.conviction-universe-rank.v1"
    assert rank_doc.live_execution_enabled is False
    assert rank_doc.paper_only is True
    assert rank_doc.unprotected_shares_count == 0
    assert rank_doc.ranked_count == 2
    assert rank_doc.entries[0].symbol == "NVDA"
    assert rank_doc.entries[0].resolved_symbol == "NVDL"
    assert rank_doc.entries[0].potential_category == "CONVICTION_LEVERAGED_ENTRY"
    assert rank_doc.entries[1].symbol == "MSFT"
    assert rank_doc.entries[1].potential_category == "LONG_TERM_CONVICTION_LEADER"
    assert [e.blended_score for e in rank_doc.entries] == [Decimal("77.9"), Decimal("60.6")]

    # Feed into build_tv_watchlist_sync_payload
    doc = {
        "generated_at_et": "2026-10-15T10:00:00-04:00",
        "active_session": "RTH",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "tickets": [],
        "standby_presets": [
            {
                "symbol": "NVDA",
                "exchange": "NASDAQ",
                "archetype": "CONVICTION_LEVERAGED_ENTRY",
                "score": 77.9,
            },
            {
                "symbol": "MSFT",
                "exchange": "NASDAQ",
                "archetype": "LONG_TERM_CONVICTION_LEADER",
                "score": 60.6,
            },
        ],
    }
    payload = build_tv_watchlist_sync_payload(
        doc,
        movers={"entries": scanner_entries},
        conviction_rank=rank_doc,
    )
    assert payload["live_execution_enabled"] is False
    assert payload["paper_only"] is True
    assert "NASDAQ:NVDL" in payload["watchlists"]["active"]["symbols"]
    assert "NASDAQ:MSFT" in payload["watchlists"]["active"]["symbols"]
    assert payload["conviction_universe_summary"]["ranked_count"] == 2
    nvda_cat = next(r for r in payload["categorized_symbols"] if r["symbol"] == "NVDA")
    assert nvda_cat["potential_category"] == "CONVICTION_LEVERAGED_ENTRY"
    assert nvda_cat["conviction_overlay"]["resolved_symbol"] == "NVDL"


def test_stage1_leveraged_and_inverse_etf_proxy_routing_with_beta_scaled_trailing() -> None:
    # Bullish NVDA -> NVDL 2x ETF proxy
    sig_bull = _make_signal(symbol="NVDA", side="LONG", natr_pct=Decimal("0.015"))
    res_bull = conv.resolve_two_stage_auto_leverage(sig_bull)
    assert res_bull.leverage_stage == "STAGE1_ETF_PROXY"
    assert res_bull.resolved_symbol == "NVDL"
    assert res_bull.effective_side == "LONG"
    assert res_bull.is_leveraged_or_inverse is True
    assert res_bull.leverage_factor == Decimal("2.0")
    assert res_bull.beta_scaled_trailing_pct <= rk.MAX_STOP_LOSS_PCT
    assert res_bull.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT
    assert res_bull.unprotected_shares_count == 0

    # 3x QQQ with wide NATR still strictly capped at Rule-612 <= 2.00%
    sig_qqq = _make_signal(
        symbol="QQQ",
        side="LONG",
        natr_pct=Decimal("0.040"),
        entry_price=Decimal("75.00"),
    )
    res_qqq = conv.resolve_two_stage_auto_leverage(sig_qqq)
    assert res_qqq.resolved_symbol == "TQQQ"
    assert res_qqq.leverage_factor == Decimal("3.0")
    assert res_qqq.beta_scaled_trailing_pct == rk.MAX_STOP_LOSS_PCT
    assert res_qqq.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT

    # Bearish non-ETB / OVERNIGHT SHORT on SOXX -> SOXS inverse ETF proxy (LONG)
    sig_short = _make_signal(
        symbol="SOXX",
        exchange="AMEX",
        side="SHORT",
        etb_available=False,
        session="OVERNIGHT",
        macro_regime=-1,
        crash_detected=True,
        entry_price=Decimal("24.50"),
    )
    res_short = conv.resolve_two_stage_auto_leverage(sig_short)
    assert res_short.leverage_stage == "STAGE1_ETF_PROXY"
    assert res_short.resolved_symbol == "SOXS"
    assert res_short.effective_side == "LONG"
    assert res_short.is_leveraged_or_inverse is True
    assert res_short.leverage_factor == Decimal("3.0")
    assert res_short.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT


def test_stage2_vol_targeted_margin_and_crash_regime_delevering() -> None:
    # Bull low-vol -> Stage 2 margin > 1.0x up to 2.0x
    sig_low_vol = _make_signal(
        symbol="AAPL",
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
        research_conviction_score=Decimal("90.00"),
        macro_regime=1,
        crash_detected=False,
    )
    res_margin = conv.resolve_two_stage_auto_leverage(sig_low_vol, prefer_etf_proxy=False)
    assert res_margin.leverage_stage == "STAGE2_VOL_MARGIN"
    assert res_margin.resolved_symbol == "AAPL"
    assert res_margin.is_leveraged_or_inverse is False
    assert Decimal("1.00") < res_margin.leverage_factor <= Decimal("2.00")
    assert res_margin.delevered_by_regime_or_crash is False
    assert Decimal(res_margin.sized_shares) * abs(
        sig_low_vol.entry_price - res_margin.rule_612_stop_price
    ) <= sig_low_vol.equity_usd * Decimal("0.0050")

    # Even at max 2.00% Rule-612 stop, Stage 2 margin sizing NEVER exceeds the $500 stop-loss budget
    sig_wide_stop = _make_signal(
        symbol="AAPL",
        entry_price=Decimal("100.00"),
        desired_stop_price=Decimal("98.00"),
        natr_pct=Decimal("0.060"),
        equity_usd=Decimal("100000"),
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
        research_conviction_score=Decimal("100.00"),
    )
    res_wide = conv.resolve_two_stage_auto_leverage(
        sig_wide_stop,
        prefer_etf_proxy=False,
        risk_per_trade_pct=Decimal("0.0050"),
        max_notional_pct=Decimal("0.20"),
    )
    assert res_wide.leverage_stage == "STAGE2_VOL_MARGIN"
    assert res_wide.sized_shares <= 250
    assert Decimal(res_wide.sized_shares) * abs(
        sig_wide_stop.entry_price - res_wide.rule_612_stop_price
    ) <= Decimal("500.00")

    # Crash / bear regime on LONG -> refuses 2x ETF proxy AND de-levers <= 1.0x
    sig_crash = _make_signal(
        symbol="NVDA",
        side="LONG",
        macro_regime=-1,
        crash_detected=True,
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
    )
    res_crash = conv.resolve_two_stage_auto_leverage(sig_crash, prefer_etf_proxy=True)
    assert res_crash.resolved_symbol == "NVDA"
    assert res_crash.is_leveraged_or_inverse is False
    assert res_crash.leverage_stage == "UNLEVERED_DELEVERED"
    assert res_crash.leverage_factor <= Decimal("1.00")
    assert res_crash.delevered_by_regime_or_crash is True
    assert res_crash.delever_reason is not None

    # Neutral regime or elevated VIX (>= 25) caps <= 1.0x
    sig_vix = _make_signal(
        symbol="AAPL",
        macro_regime=0,
        stress_vix_level=Decimal("26.5"),
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
    )
    res_vix = conv.resolve_two_stage_auto_leverage(sig_vix, prefer_etf_proxy=False)
    assert res_vix.leverage_factor <= Decimal("1.00")
    assert res_vix.delevered_by_regime_or_crash is True


def test_risk_fuse_and_exit_rate_reserve_block_entries() -> None:
    sig = _make_signal(symbol="NVDA")

    # Daily drawdown breaker tripped at -1.50%
    breaker = rk.DailyDrawdownBreaker(start_equity=Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1500")) is False
    res_tripped = conv.resolve_two_stage_auto_leverage(sig, drawdown_breaker=breaker)
    assert res_tripped.entry_allowed is False
    assert res_tripped.sized_shares == 0
    assert res_tripped.blocked_reason == "DAILY_DRAWDOWN_FUSE_TRIPPED"

    # Rate budget preserving >= 10% for protective exits
    budget = rk.ProtectiveExitRateBudget(max_rpm=10)  # exit_reserve_rpm == 1, entry limit == 9
    for idx in range(9):
        assert budget.try_consume(float(idx), is_exit=False) is True
    res_rate = conv.resolve_two_stage_auto_leverage(sig, rate_budget=budget, now_s=10.0)
    assert res_rate.entry_allowed is False
    assert res_rate.sized_shares == 0
    assert res_rate.blocked_reason == "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
    # Exit slot remains available
    assert budget.try_consume(10.0, is_exit=True) is True


def test_explicit_financing_and_etf_decay_cost_modeling_for_falsification() -> None:
    # Stage 1: 3x ETF proxy carries explicit expense ratio + 0.5 * L*(L-1) * sigma^2 / 252 decay
    sig_etf = _make_signal(
        symbol="QQQ",
        realized_vol_annual=Decimal("0.40"),
        hold_days_estimate=10,
    )
    res_etf = conv.resolve_two_stage_auto_leverage(sig_etf)
    assert res_etf.cost_model.daily_expense_bps > Decimal("0")
    assert res_etf.cost_model.daily_vol_decay_bps > Decimal("0")
    assert res_etf.cost_model.daily_financing_bps == Decimal("0")
    assert res_etf.cost_model.total_holding_drag_bps > res_etf.cost_model.total_daily_drag_bps

    # Stage 2: 2x margin multiplier carries financing on borrowed 1x with zero ETF variance decay
    sig_margin = _make_signal(
        symbol="AAPL",
        realized_vol_annual=Decimal("0.12"),
        target_vol_annual=Decimal("0.30"),
        research_conviction_score=Decimal("100.00"),
        hold_days_estimate=10,
    )
    res_margin = conv.resolve_two_stage_auto_leverage(sig_margin, prefer_etf_proxy=False)
    assert res_margin.leverage_factor == Decimal("2.0000")
    assert res_margin.cost_model.daily_financing_bps > Decimal("0")
    assert res_margin.cost_model.daily_vol_decay_bps == Decimal("0")

    # Apply 1x and 2x cost drag to trade returns for 6-gate falsification
    raw_rets = [0.010, 0.012, -0.004]
    adj_1x = conv.apply_leverage_costs_to_trade_returns(raw_rets, res_etf, cost_multiplier=1.0)
    adj_2x = conv.apply_leverage_costs_to_trade_returns(raw_rets, res_etf, cost_multiplier=2.0)
    expected_drag = float(res_etf.cost_model.total_holding_drag_fraction)
    assert adj_1x[0] == pytest.approx(0.010 * 3.0 - expected_drag)
    assert adj_2x[0] == pytest.approx(0.010 * 3.0 - 2.0 * expected_drag)
    assert all(r2 < r1 for r1, r2 in zip(adj_1x, adj_2x, strict=True))


def test_research_levered_conviction_falsification_bridge_and_classifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        disc.classify_potential_category(
            symbol="AAPL",
            session="RTH",
            move_pct=1.5,
            rvol=1.3,
            vol_buildup_ratio=1.1,
            hidden_volume_ratio=0.9,
            darkpool_trf_ratio=0.2,
            trf_block_ratio=0.1,
            macro_regime=1,
            peak_confirmed=False,
            premarket_ignition=False,
            sudden_volume_surge=False,
            technical_alignment_score=62.0,
            research_conviction_score=85.0,
            has_leveraged_proxy=False,
        )
        == "LONG_TERM_CONVICTION_LEADER"
    )
    assert (
        disc.classify_potential_category(
            symbol="NVDA",
            session="RTH",
            move_pct=2.0,
            rvol=1.5,
            vol_buildup_ratio=1.3,
            hidden_volume_ratio=1.0,
            darkpool_trf_ratio=0.2,
            trf_block_ratio=0.1,
            macro_regime=1,
            peak_confirmed=False,
            premarket_ignition=False,
            sudden_volume_surge=False,
            technical_alignment_score=70.0,
            research_conviction_score=90.0,
            has_leveraged_proxy=True,
        )
        == "CONVICTION_LEVERAGED_ENTRY"
    )

    spec_ldr = eng.compute_non_noise_min_trail_spec(
        symbol="AAPL",
        entry_price=Decimal("220.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.015"),
        archetype="LONG_TERM_CONVICTION_LEADER",
    )
    spec_lev = eng.compute_non_noise_min_trail_spec(
        symbol="NVDL",
        entry_price=Decimal("65.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.030"),
        archetype="CONVICTION_LEVERAGED_ENTRY",
    )
    assert Decimal(str(spec_ldr["non_noise_min_trail_pct"])) <= rk.MAX_STOP_LOSS_PCT
    assert Decimal(str(spec_lev["non_noise_min_trail_pct"])) <= rk.MAX_STOP_LOSS_PCT

    sig = _make_signal(symbol="NVDA", hold_days_estimate=5)
    resolved = conv.resolve_two_stage_auto_leverage(sig)

    captured_calls: list[list[float]] = []

    def _fake_falsify(
        rets: Iterable[float], *, n_trials_total: int, **kwargs: object
    ) -> dict[str, object]:
        del n_trials_total, kwargs
        captured_calls.append([float(x) for x in rets])
        return {"promoted": True, "verdict": "PROMOTE", "hac_t_raw": 4.2}

    monkeypatch.setattr(res_mod, "falsify_trade_returns", _fake_falsify)
    # Fail-closed Gate 1: promotion is refused when L1 hftbacktest markout evidence is absent
    rep_no_l1 = res_mod.evaluate_levered_conviction_falsification(
        unlevered_trade_returns=[0.012] * 60,
        resolution=resolved,
        n_trials_total=10,
    )
    assert rep_no_l1["gate1_l1_markout_passed"] is False
    assert rep_no_l1["promoted_1x_and_2x"] is False

    captured_calls.clear()
    rep = res_mod.evaluate_levered_conviction_falsification(
        unlevered_trade_returns=[0.012] * 60,
        resolution=resolved,
        n_trials_total=10,
        precomputed_l1_markout=fixed_horizon_l1_receipt(
            "BUY", fills=res_mod.MIN_CPCV_SAMPLES, markout_bps=1.25
        ),
    )
    assert rep["gate1_l1_markout_passed"] is True
    assert rep["promoted_1x_and_2x"] is True
    assert rep["resolved_symbol"] == "NVDL"
    assert rep["is_leveraged_or_inverse"] is True
    assert len(captured_calls) == 2
    assert captured_calls[1][0] < captured_calls[0][0]


def test_rank_conviction_universe_rate_budget_order_invariant() -> None:
    sig_ibm = _make_signal(
        symbol="IBM",
        exchange="NYSE",
        research_conviction_score=Decimal("95.00"),
        daily_scanner_score=Decimal("85.00"),
    )
    sig_aapl = _make_signal(
        symbol="AAPL",
        exchange="NASDAQ",
        research_conviction_score=Decimal("95.00"),
        daily_scanner_score=Decimal("85.00"),
    )

    budget_a = rk.ProtectiveExitRateBudget(max_rpm=10)
    budget_b = rk.ProtectiveExitRateBudget(max_rpm=10)
    for idx in range(8):
        assert budget_a.try_consume(float(idx), is_exit=False) is True
        assert budget_b.try_consume(float(idx), is_exit=False) is True

    rank_ibm_first = conv.rank_conviction_universe(
        [sig_ibm, sig_aapl],
        top_k=1,
        rate_budget=budget_a,
    )
    rank_aapl_first = conv.rank_conviction_universe(
        [sig_aapl, sig_ibm],
        top_k=1,
        rate_budget=budget_b,
    )

    assert rank_ibm_first.ranked_count == 1
    assert rank_aapl_first.ranked_count == 1
    assert rank_ibm_first.entries[0].symbol == "AAPL"
    assert rank_aapl_first.entries[0].symbol == "AAPL"
    assert rank_ibm_first.entries[0].leverage_resolution.entry_allowed is True
    assert rank_aapl_first.entries[0].leverage_resolution.entry_allowed is True


def test_the_blended_score_decides_the_rank() -> None:
    """AMD has the best scanner score and NVDA the best research score, TSLA the best blend."""
    signals = [
        _make_signal(
            symbol=symbol,
            research_conviction_score=Decimal(research),
            daily_scanner_score=Decimal(scanner),
        )
        for symbol, research, scanner in (("AMD", 70, 100), ("NVDA", 100, 60), ("TSLA", 95, 92))
    ]
    (best,) = conv.rank_conviction_universe(signals, top_k=1).entries
    assert (best.symbol, best.blended_score) == ("TSLA", Decimal("93.2"))
