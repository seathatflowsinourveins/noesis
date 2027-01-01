"""Tests for ADR-0040 / ADR-0044 MTF playback confidence, auto-leverage & climax reverse."""

from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import AccountStatus, AssetExchange
from alpaca.trading.models import Asset, TradeAccount
from pydantic import ValidationError
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import risk as rk
from tier0_sota.live import execution, runner, scanner
from tier0_sota.live import paper_farm as pf
from tier0_sota.tv import tickets

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PREWALL_NS = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000
POSTWALL_NS = int(datetime(2026, 10, 16, 0, 0, 1, tzinfo=UTC).timestamp()) * 1_000_000_000


class _FakeDataClient:
    """Deterministic quote provider for admit_pending_reverse_on_tick tests."""

    def __init__(self, quotes: dict[str, tuple[float, float]], now_utc: datetime) -> None:
        self.quotes = quotes
        self.now_utc = now_utc

    def get_stock_latest_quote(self, req: Any) -> dict[str, SimpleNamespace]:
        sym = str(req.symbol_or_symbols).upper()
        bid, ask = self.quotes[sym]
        return {sym: SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=self.now_utc)}


def _write_clean_tca_manifest(manifest_dir: pathlib.Path) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": True,
                "liquid_ge10_within_2x_envelope": True,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )


def _make_trade_account(
    *,
    equity: str = "100000",
    multiplier: str = "4",
) -> TradeAccount:
    eq_d = Decimal(equity)
    mult_d = Decimal(multiplier)
    return TradeAccount(
        id=uuid4(),
        account_number="ALPACA_TEST_039",
        status=AccountStatus.ACTIVE,
        equity=equity,
        last_equity=equity,
        buying_power=str(eq_d * mult_d),
        effective_buying_power=str(eq_d * mult_d),
        regt_buying_power=str(eq_d * Decimal("2")),
        non_marginable_buying_power=equity,
        multiplier=multiplier,
        initial_margin="0",
        maintenance_margin="0",
        sma=equity,
        daytrading_buying_power=None,
        pattern_day_trader=None,
        daytrade_count=None,
    )


def _make_asset(
    symbol: str,
    *,
    marginable: bool = True,
    shortable: bool = True,
    margin_requirement_long: str | None = "25",
    margin_requirement_short: str | None = "30",
    exchange: AssetExchange = AssetExchange.NASDAQ,
) -> Asset:
    return Asset.model_validate(
        {
            "id": str(uuid4()),
            "class": "us_equity",
            "exchange": exchange.value,
            "symbol": symbol,
            "status": "active",
            "tradable": True,
            "marginable": marginable,
            "shortable": shortable,
            "fractionable": True,
            "margin_requirement_long": margin_requirement_long,
            "margin_requirement_short": margin_requirement_short,
        }
    )


def _make_signal(**overrides: Any) -> conv.ConvictionSignalInput:
    base: dict[str, Any] = {
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "as_of_ns": PREWALL_NS,
        "sec_accepted_ns": PREWALL_NS - 600_000_000_000,
        "prewall_cutoff_date": "2026-10-15",
        "enforce_prewall": True,
        "research_conviction_score": Decimal("90.00"),
        "thesis_horizon": "LONG_TERM_COMPOUNDER",
        "side": "LONG",
        "realized_vol_annual": Decimal("0.22"),
        "target_vol_annual": Decimal("0.30"),
        "macro_regime": 1,
        "crash_detected": False,
        "stress_vix_level": Decimal("16.0"),
        "etb_available": True,
        "session": "RTH",
        "natr_pct": Decimal("0.015"),
        "entry_price": Decimal("130.00"),
        "equity_usd": Decimal("100000"),
        "hold_days_estimate": 5,
    }
    base.update(overrides)
    return conv.ConvictionSignalInput.model_validate(base)


def _make_extreme_quality_input(**overrides: Any) -> conv.SymbolPlaybackQualityInput:
    base: dict[str, Any] = {
        "symbol": "NVDA",
        "side": "LONG",
        "session": "PRE_MARKET",
        "spread_bps": Decimal("10.0"),
        "dollar_vol_usd": Decimal("45000000"),
        "natr_pct": Decimal("0.015"),
        "mtf_alignment_score": Decimal("92.0"),
        "intervals_available_count": 5,
        "tod_rvol": Decimal("3.2"),
        "bar_vol_ratio": Decimal("4.2"),
        "vol_zscore": Decimal("3.5"),
        "move_from_open_pct": Decimal("2.8"),
        "n_ignition_events": 145,
        "n_reconcile_events": 12,
        "ignition_1r_hit_rate": Decimal("0.64"),
        "ignition_stop_survival_rate": Decimal("0.88"),
        "reconcile_reversal_hit_rate": Decimal("0.68"),
        "macro_regime": 1,
        "stress_vix_level": Decimal("16.0"),
        "research_conviction_score": Decimal("90.0"),
    }
    base.update(overrides)
    return conv.SymbolPlaybackQualityInput.model_validate(base)


def test_risk_kernel_sha256_preserved_and_strict_contracts() -> None:
    """ADR-0039 preserves risk.py SHA-256 and enforces fail-closed Pydantic v2 guards."""
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert conv.RISK_KERNEL_SHA256 == EXPECTED_RISK_SHA256

    assert Decimal("15") == conv.DEFAULT_SCARCITY_PRIOR_STRENGTH
    assert Decimal("0.80") == conv.DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN
    assert Decimal("82.00") == conv.DEFAULT_MAX_LEVERAGE_QUALITY_MIN
    assert conv.DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE == 8
    prior = conv.SymbolPlaybackQualityInput(symbol="NVDA")
    assert prior.ignition_1r_hit_rate == Decimal("0.4095")
    assert prior.ignition_stop_survival_rate == Decimal("0.7358")
    assert prior.reconcile_reversal_hit_rate == Decimal("0.50")
    assert Decimal("3.50") == conv.DEFAULT_CLIMAX_VOL_RATIO_MIN
    assert Decimal("5.00") == conv.DEFAULT_CLIMAX_HIGH_CONVICTION_VOL_RATIO
    assert Decimal("0.35") == conv.DEFAULT_CLIMAX_WICK_REJECTION_MIN
    assert Decimal("2.00") == conv.DEFAULT_CLIMAX_EXTENSION_R_MIN
    assert Decimal("2.00") == conv.DEFAULT_CLIMAX_EXTENSION_NATR_MIN
    assert Decimal("0.55") == conv.DEFAULT_RECONCILE_CONFIDENCE_MIN

    with pytest.raises(ValidationError):
        conv.SymbolPlaybackQualityInput.model_validate(
            {"symbol": "NVDA", "unexpected_extra_field": 1}
        )
    with pytest.raises(ValidationError):
        conv.SymbolPlaybackQualityInput.model_validate(
            {"symbol": "NVDA", "live_execution_enabled": True}
        )
    with pytest.raises(ValueError, match="Post-wall"):
        conv.SymbolPlaybackQualityInput(symbol="NVDA", prewall_cutoff_date="2026-10-16")
    with pytest.raises(ValidationError):
        conv.ExtremeVolumeReconcileInput.model_validate(
            {
                "symbol": "NVDA",
                "position_side": "LONG",
                "current_price": Decimal("140"),
                "vwap_price": Decimal("135"),
                "reconcile_level_px": Decimal("141"),
                "live_execution_enabled": True,
            }
        )

    opp = conv.evaluate_symbol_opportunity_confidence(_make_extreme_quality_input())
    assert (opp.side, opp.session) == ("LONG", "PRE_MARKET")
    with pytest.raises(ValueError, match="does not match"):
        conv.resolve_quality_confidence_auto_leverage(
            _make_signal(side="SHORT", session="PRE_MARKET"), opp
        )
    with pytest.raises(ValueError, match="does not match"):
        conv.resolve_quality_confidence_auto_leverage(_make_signal(session="RTH"), opp)
    closed_dec = conv.resolve_quality_confidence_auto_leverage(_make_signal(session="CLOSED"), opp)
    assert closed_dec.tier == "DISARMED"
    assert closed_dec.sized_shares == 0


def test_scarcity_empirical_bayes_penalizes_thin_history_and_unlocks_proxy_and_margin() -> None:
    """EB shrinkage (k_prior=15, min_events=8) blocks scarce symbols and unlocks proxies."""
    # 1. Scarce recent microcap with noisy 100% win rate on n=2 events -> strictly penalized.
    scarce_inp = _make_extreme_quality_input(
        symbol="KRSA",
        spread_bps=Decimal("18.0"),
        dollar_vol_usd=Decimal("8000000"),
        natr_pct=Decimal("0.025"),
        mtf_alignment_score=Decimal("88.0"),
        intervals_available_count=2,
        bar_vol_ratio=Decimal("4.5"),
        vol_zscore=Decimal("3.4"),
        move_from_open_pct=Decimal("3.0"),
        n_ignition_events=2,
        n_reconcile_events=0,
        ignition_1r_hit_rate=Decimal("1.00"),
        ignition_stop_survival_rate=Decimal("1.00"),
        research_conviction_score=Decimal("80.0"),
    )
    scarce_conf = conv.evaluate_symbol_opportunity_confidence(scarce_inp)
    assert scarce_conf.scarcity_penalized is True
    assert scarce_conf.scarcity_weight == (Decimal("2") / Decimal("17")).quantize(
        Decimal("0.000001")
    )
    assert scarce_conf.interval_coverage == Decimal("0.400000")
    assert scarce_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"

    scarce_sig = _make_signal(symbol="KRSA", session="PRE_MARKET", natr_pct=Decimal("0.025"))
    scarce_dec = conv.resolve_quality_confidence_auto_leverage(scarce_sig, scarce_conf)
    assert scarce_dec.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert scarce_dec.leverage_stage == "UNLEVERED_DELEVERED"
    assert scarce_dec.leverage_factor <= Decimal("1.0")
    assert scarce_dec.is_leveraged_or_inverse is False
    assert scarce_dec.risk_per_trade_pct == Decimal("0.002500")
    assert scarce_dec.single_tranche_notional_pct == Decimal("0.1000")
    assert scarce_dec.arm_house_money_pyramid is False
    assert scarce_dec.arm_rth_pyramid_on_open is False

    # Even a proxy-eligible symbol with n_ignition_events=7 (< 8) cannot unlock Stage-1 ETF or >1x.
    scarce_nvda_conf = conv.evaluate_symbol_opportunity_confidence(
        _make_extreme_quality_input(n_ignition_events=7, session="RTH")
    )
    assert scarce_nvda_conf.scarcity_penalized is True
    assert scarce_nvda_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    scarce_nvda_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_signal(symbol="NVDA", session="RTH"),
        scarce_nvda_conf,
        prefer_etf_proxy=True,
    )
    assert scarce_nvda_dec.resolved_symbol == "NVDA"
    assert scarce_nvda_dec.is_leveraged_or_inverse is False
    assert scarce_nvda_dec.leverage_factor <= Decimal("1.0")
    assert scarce_nvda_dec.arm_house_money_pyramid is False

    # 2. Liquid NVDA premarket extreme-volume ignition -> unlocks MAX_AUTO_LEVERAGE_EXTREME_VOLUME.
    nvda_pm_conf = conv.evaluate_symbol_opportunity_confidence(_make_extreme_quality_input())
    assert nvda_pm_conf.scarcity_penalized is False
    assert nvda_pm_conf.early_extreme_volume_confirmed is True
    assert nvda_pm_conf.confidence_score >= conv.DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN
    assert nvda_pm_conf.opportunity_quality_score >= conv.DEFAULT_MAX_LEVERAGE_QUALITY_MIN
    assert nvda_pm_conf.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"

    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000", multiplier="4"))
    nvda_policy = conv.extract_asset_margin_policy(_make_asset("NVDA"), side="LONG")

    pm_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_signal(session="PRE_MARKET"),
        nvda_pm_conf,
        margin_snapshot=snap,
        asset_policy=nvda_policy,
        prefer_etf_proxy=False,
    )
    assert pm_dec.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert pm_dec.leverage_stage == "STAGE2_VOL_MARGIN"
    assert pm_dec.arm_rth_pyramid_on_open is True
    assert pm_dec.arm_house_money_pyramid is False
    assert pm_dec.protection_order_type == "STOP_LIMIT"
    assert pm_dec.stop_limit_collar_bps == Decimal("25.0")
    assert pm_dec.rule_612_stop_distance_pct <= Decimal("0.0150")
    assert pm_dec.single_tranche_notional_pct <= Decimal("1.00")
    assert pm_dec.target_cumulative_notional_mult <= Decimal("2.00")
    assert pm_dec.worst_case_tranche_loss_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert pm_dec.unprotected_shares_count == 0
    assert pm_dec.paper_only is True and pm_dec.live_execution_enabled is False

    # RTH unlocks 4.00x target house-money pyramid on 1x marginable NVDA.
    nvda_rth_conf = conv.evaluate_symbol_opportunity_confidence(
        _make_extreme_quality_input(session="RTH")
    )
    rth_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_signal(session="RTH"),
        nvda_rth_conf,
        margin_snapshot=snap,
        asset_policy=nvda_policy,
        prefer_etf_proxy=False,
    )
    assert rth_dec.arm_house_money_pyramid is True
    assert rth_dec.rth_pyramid_target_mult == Decimal("4.0000")
    assert rth_dec.target_cumulative_notional_mult == Decimal("4.0000")
    assert rth_dec.rule_612_stop_distance_pct <= Decimal("0.0200")

    # 3. Verified Stage-1 ETF proxies (NVDA->NVDL/NVDS, SOXX->SOXL/SOXS, QQQ->TQQQ/SQQQ,
    # TSLA->TSLL/TSLQ, MSTR->MSTU/MSTZ) unlock without stacking margin > 1.00x.
    expected_pairs = [
        ("NVDA", "NVDL", "NVDS"),
        ("SOXX", "SOXL", "SOXS"),
        ("QQQ", "TQQQ", "SQQQ"),
        ("TSLA", "TSLL", "TSLQ"),
        ("MSTR", "MSTU", "MSTZ"),
    ]
    for sym, long_proxy, short_proxy in expected_pairs:
        c_long = conv.evaluate_symbol_opportunity_confidence(
            _make_extreme_quality_input(symbol=sym, side="LONG", session="RTH", macro_regime=1)
        )
        d_long = conv.resolve_quality_confidence_auto_leverage(
            _make_signal(symbol=sym, side="LONG", session="RTH", macro_regime=1),
            c_long,
            margin_snapshot=snap,
            prefer_etf_proxy=True,
        )
        assert d_long.resolved_symbol == long_proxy
        assert d_long.leverage_stage == "STAGE1_ETF_PROXY"
        assert d_long.is_leveraged_or_inverse is True
        assert d_long.target_cumulative_notional_mult == Decimal("1.00")
        assert d_long.arm_house_money_pyramid is False

        c_short = conv.evaluate_symbol_opportunity_confidence(
            _make_extreme_quality_input(symbol=sym, side="SHORT", session="RTH", macro_regime=-1)
        )
        d_short = conv.resolve_quality_confidence_auto_leverage(
            _make_signal(
                symbol=sym, side="SHORT", session="RTH", macro_regime=-1, etb_available=False
            ),
            c_short,
            margin_snapshot=snap,
            prefer_etf_proxy=True,
        )
        assert d_short.resolved_symbol == short_proxy
        assert d_short.effective_side == "LONG"
        assert d_short.leverage_stage == "STAGE1_ETF_PROXY"
        assert d_short.is_leveraged_or_inverse is True
        assert d_short.target_cumulative_notional_mult == Decimal("1.00")

    # 4. DailyDrawdownBreaker (-1.50%) & ProtectiveExitRateBudget (>= 10% exit reserve) block entry.
    tripped_breaker = rk.DailyDrawdownBreaker(start_equity=Decimal("100000"))
    tripped_breaker.update(realized_pnl=Decimal("-1600"), unrealized_pnl=Decimal("0"))
    assert tripped_breaker.allow_entry() is False
    blocked_fuse = conv.resolve_quality_confidence_auto_leverage(
        _make_signal(session="RTH"),
        nvda_rth_conf,
        drawdown_breaker=tripped_breaker,
    )
    assert blocked_fuse.entry_allowed is False
    assert blocked_fuse.sized_shares == 0
    assert blocked_fuse.blocked_reason == "DAILY_DRAWDOWN_FUSE_TRIPPED"

    tight_budget = rk.ProtectiveExitRateBudget(max_rpm=10, exit_reserve_fraction=Decimal("0.10"))
    for idx in range(9):
        assert tight_budget.try_consume(100.0 + idx * 0.1, is_exit=False) is True
    blocked_rpm = conv.resolve_quality_confidence_auto_leverage(
        _make_signal(session="RTH"),
        nvda_rth_conf,
        rate_budget=tight_budget,
        now_s=101.0,
    )
    assert blocked_rpm.entry_allowed is False
    assert blocked_rpm.sized_shares == 0
    assert blocked_rpm.blocked_reason == "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
    # Exit slot remains reserved and usable even when entry is blocked.
    assert tight_budget.try_consume(101.1, is_exit=True) is True


@pytest.mark.parametrize(
    ("spread_bps", "tier", "leverage"),
    [
        (0.0, "MAX_AUTO_LEVERAGE_EXTREME_VOLUME", 4.0),
        (15.0, "MAX_AUTO_LEVERAGE_EXTREME_VOLUME", 4.0),
        (15.1, "SCARCE_OR_LOW_CONFIDENCE", 0.5),
        (None, "SCARCE_OR_LOW_CONFIDENCE", 0.5),
    ],
)
def test_an_unknown_spread_gets_no_leverage(
    spread_bps: float | None, tier: str, leverage: float
) -> None:
    """In regular hours a spread of at most 15 bps may get leverage. Unknown is not enough."""
    row = {
        "symbol": "NVDA",
        "session": "RTH",
        "last_price": 130.0,
        "daily_change_pct": 2.8,
        "move_from_open_pct": 2.8,
        "dollar_vol": 45_000_000.0,
        "spread_bps": spread_bps,
        "tod_rvol": 3.2,
        "bar_vol_ratio": 4.2,
        "vol_buildup_ratio": 2.4,
        "vol_zscore": 3.5,
        "mtf_summary": {"mtf_alignment_score": 92.0, "intervals_available_count": 5},
        "macro_regime": 1,
        "stress_vix_level": 16.0,
    }
    edge = {
        "n_ignition_events": 145,
        "n_reconcile_events": 12,
        "ignition_1r_hit_rate": 0.64,
        "ignition_stop_survival_rate": 0.88,
        "research_conviction_score": 90.0,
        "spread_bps_est": 6.0,  # worked out from past volume, not from a quote
    }
    (hint,), _, _ = scanner.compute_first_hint_unusual_volume_movers(
        [row], historical_edge_by_symbol={"NVDA": edge}
    )
    assert hint["recommended_auto_leverage_tier"] == tier
    assert tickets._extract_m4_early_mover_fields(hint)["max_permitted_leverage"] == leverage
    assert hint["historical_context"]["spread_bps_est"] == 6.0
    # The paper side reads the same card, and also rows that come without a history.
    for paper_row in (hint, row | edge | {"side": "LONG"}):
        paper = pf.build_opportunity_from_mover_row(paper_row)
        assert paper is not None
        assert paper.leverage_tier == tier


@pytest.mark.parametrize(
    "missing",
    [
        "spread_bps",
        "dollar_vol_usd",
        "natr_pct",
        "ignition_1r_hit_rate",
        "research_conviction_score",
    ],
)
def test_missing_opportunity_evidence_holds_not_defaults(missing: str) -> None:
    row = _make_extreme_quality_input().model_dump() | {"playback_scarcity": {}}

    def extract() -> conv.SymbolOpportunityConfidence | None:
        return pf._extract_opportunity_confidence_from_row(
            row, source="NVDA", side="LONG", session="PRE_MARKET", macro_regime=1
        )

    assert extract() == conv.evaluate_symbol_opportunity_confidence(_make_extreme_quality_input())
    del row[missing]
    assert extract() is None
    row[missing] = "NaN"
    assert extract() is None


def test_paper_farm_entry_planning_wave12a_compatibility_and_grand_ranking_alignment(
    tmp_path: pathlib.Path,
) -> None:
    """paper_farm integrates Wave 12A decisive sizing, ADR-0039 auto-leverage, and grand ranking."""
    fixed_premarket = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(session="PRE_MARKET", start=fixed_premarket)
    sim_pa2 = FaultInjectingAlpacaSim(session="PRE_MARKET", start=fixed_premarket)
    sim_pa3 = FaultInjectingAlpacaSim(session="PRE_MARKET", start=fixed_premarket)
    assert sim.now == fixed_premarket
    assert sim_pa2.now == fixed_premarket
    assert sim_pa3.now == fixed_premarket
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, shortable=True, margin_requirement_long="25")
    sim.set_asset("KRSA", marginable=True, shortable=False, margin_requirement_long="50")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": sim_pa2,
            "ALPACA_PA3": sim_pa3,
        },
    )
    runner.refresh_accounts(farm, sim.now, "PRE_MARKET", publish=False)

    scanner_doc = {
        "generated_at_utc": sim.now.isoformat(),
        "macro_regime": {"regime": 1, "stress_vix_level": 16.0, "crash_detected": False},
        "entries": [
            {
                "symbol": "NVDA",
                "session": "PRE_MARKET",
                "side": "BUY",
                "last_price": 130.0,
                "natr_pct": 0.015,
                "spread_bps": 6.0,
                "dollar_volume": 500_000_000.0,
                "move_from_open_pct": 2.8,
                "tod_rvol": 3.2,
                "bar_vol_ratio": 4.2,
                "vol_buildup_ratio": 2.4,
                "vol_zscore": 3.5,
                "first_hint_uv_ignition": True,
                "positive_prewall_edge": True,
                "extreme_mover_eligible": True,
                "mtf_summary": {
                    "1m": "UP",
                    "5m": "UP",
                    "15m": "UP",
                    "1h": "UP",
                    "1D": "UP",
                    "mtf_alignment_score": 92.0,
                    "intervals_available_count": 5,
                },
            },
            {
                "symbol": "KRSA",
                "session": "PRE_MARKET",
                "side": "BUY",
                "last_price": 14.0,
                "natr_pct": 0.025,
                "spread_bps": 42.0,
                "dollar_volume": 2_000_000.0,
                "extreme_mover_eligible": True,
            },
        ],
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "top_candidates": [
                {
                    "grand_rank": 1,
                    "symbol": "NVDA",
                    "side": "BUY",
                    "opportunity_track": "EARLY_MOMENTUM_IGNITION",
                    "grand_rank_score": 93.5,
                    "confidence_score": 91.0,
                    "confidence_tier": "DECISIVE_TIER_S",
                    "opportunity_quality_score": 92.0,
                    "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                    "playback_scarcity": {
                        "scarcity_tier": "RICH",
                        "playback_events_n": 145,
                        "n_ignition_events": 133,
                        "reconcile_events_n": 12,
                        "mtf_intervals_available": 5,
                        "mtf_coverage_ratio": 1.0,
                        "shrunk_hit_1r_rate": 0.64,
                        "shrunk_rule612_survival_rate": 0.88,
                        "shrunk_reconcile_hit_rate": 0.68,
                        "playback_confidence": 0.88,
                    },
                    "volume_breakpoint": {
                        "tod_rvol": 3.2,
                        "bar_vol_ratio": 4.2,
                        "vol_zscore": 3.5,
                        "vol_buildup_ratio": 2.4,
                        "hidden_volume_ratio": 1.8,
                        "darkpool_trf_ratio": 0.42,
                        "extreme_early_vol_breakpoint": True,
                    },
                    "auto_leverage_plan": {
                        "max_leverage_eligible": True,
                        "leverage_stage": "STAGE2_VOL_MARGIN",
                        "resolved_symbol": "NVDA",
                        "target_leverage_factor": 2.0,
                        "blocked_reason": None,
                    },
                }
            ],
            "disarmed_candidates": [{"symbol": "KRSA", "reason": "WIDE_SPREAD_GT_35BPS"}],
        },
    }
    rows = pf._paper_scanner_rows(scanner_doc, {"NVDA": 0.008})
    assert rows["KRSA"]["extreme_mover_eligible"] is False
    assert "playback_scarcity" in rows["NVDA"]

    # KRSA is disarmed -> route_situations returns None.
    assert (
        farm.route_situations(
            rows["KRSA"],
            rows,
            macro_regime=1,
            session="PRE_MARKET",
        )
        is None
    )

    # NVDA runs Wave 12A decisive entry + ADR-0039 resolve_quality_confidence_auto_leverage.
    rows["NVDA"]["conviction_stage"] = "STAGE2_VOL_MARGIN"
    plan = farm.route_situations(
        rows["NVDA"],
        rows,
        macro_regime=1,
        session="PRE_MARKET",
    )
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.decisive_confidence_score is not None
    assert plan.confidence_tier == "DECISIVE_TIER_S"
    assert plan.symbol_quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    # The rank's hit rate already holds the prior, so the plan keeps it as it is.
    assert (plan.expected_hit_rate_1r, plan.n_ignition_events) == (Decimal("0.64"), 133)
    assert plan.opportunity_leverage is not None
    assert plan.opportunity_leverage.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert plan.opportunity_leverage.arm_rth_pyramid_on_open is True
    assert plan.auto_leverage_plan is not None
    assert plan.auto_leverage_plan["max_leverage_eligible"] is True
    assert plan.auto_leverage_plan["resolved_symbol"] == "NVDA"
    assert plan.lossless_protection is not None
    assert plan.lossless_protection["session_order_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert plan.lossless_protection["unprotected_shares_count"] == 0
    assert plan.lossless_protection["be_plus_fee_px"] > plan.lossless_protection["entry_px"]
    # A legacy null must not mask a measured count or an exact total/other-leg split.
    for key in ("n_ignition_events", "reconcile_events_n"):
        ranked = dict(rows["NVDA"])
        ranked["playback_scarcity"] = dict(ranked["playback_scarcity"], **{key: None})
        recovered = farm.route_situations(
            ranked, {"NVDA": ranked}, macro_regime=1, session="PRE_MARKET"
        )
        assert isinstance(recovered, pf.PaperLaneEntryPlan)
        assert recovered.opportunity_leverage == plan.opportunity_leverage
    incomplete = dict(rows["NVDA"])
    del incomplete["dollar_volume"]
    assert (
        farm.route_situations(
            incomplete, {"NVDA": incomplete}, macro_regime=1, session="PRE_MARKET"
        )
        is None
    )
    assert plan.paper_only is True and plan.live_execution_enabled is False

    # Tampered grand_market_ranking fails closed.
    bad_doc = json.loads(json.dumps(scanner_doc))
    bad_doc["grand_market_ranking"]["live_execution_enabled"] = True
    with pytest.raises(PermissionError, match="grand_market_ranking"):
        pf._paper_scanner_rows(bad_doc, {})

    # Genuine future-dated scanner timestamp fails closed on the real temporal guard.
    future_doc = json.loads(json.dumps(scanner_doc))
    future_doc["generated_at_utc"] = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    future_rows = pf._paper_scanner_rows(future_doc, {"NVDA": 0.008})
    assert (
        future_rows["NVDA"]["shared_ranking_gate_source_reason"] == "UNAVAILABLE_TEMPORAL_VIOLATION"
    )
    assert future_rows["NVDA"]["shared_ranking_gate_blocked"] is True
    assert future_rows["NVDA"]["extreme_mover_eligible"] is False
    future_rows["NVDA"]["conviction_stage"] = "STAGE2_VOL_MARGIN"
    assert (
        farm.route_situations(
            future_rows["NVDA"],
            future_rows,
            macro_regime=1,
            session="PRE_MARKET",
        )
        is None
    )


def test_grand_rank_posteriors_are_used_once_and_missing_counts_fail_closed() -> None:
    row = _make_extreme_quality_input().model_dump()
    playback: dict[str, Any] = {
        "shrunk_hit_1r_rate": "0.64",
        "shrunk_rule612_survival_rate": "0.88",
        "n_ignition_events": None,
        "reconcile_events_n": None,
    }
    row["playback_scarcity"] = playback

    def extract() -> conv.SymbolOpportunityConfidence | None:
        return pf._extract_opportunity_confidence_from_row(
            row, source="NVDA", side="LONG", session="PRE_MARKET", macro_regime=1
        )

    result = extract()
    assert result is not None
    assert result.n_ignition_events == 145
    # 0.55 * ((.64-.25)/.40) + 0.45 * ((.88-.40)/.50) with full coverage.
    assert result.playback_edge_confidence == Decimal("0.968250")
    # Older ranks can publish one posterior while the other rate is a raw observation.
    del playback["shrunk_rule612_survival_rate"], row["ignition_1r_hit_rate"]
    row["ignition_stop_survival_rate"] = Decimal("0.88")
    mixed = extract()
    assert mixed is not None
    assert mixed.playback_edge_confidence == Decimal("0.956083")
    del row["n_ignition_events"], row["n_reconcile_events"]
    playback["playback_events_n"] = 157
    assert extract() is None
    playback["reconcile_events_n"] = 158
    assert extract() is None
    playback.update(
        playback_events_n=0,
        reconcile_events_n=None,
        mtf_intervals_available=0,
        shrunk_hit_1r_rate="0.4095",
        shrunk_rule612_survival_rate="0.7358",
        playback_confidence=0.0795,
    )
    scarce = extract()
    assert scarce is not None and scarce.scarcity_penalized and scarce.n_ignition_events == 0
    assert scarce.interval_coverage == 0 and scarce.playback_edge_confidence == 0
    assert scarce.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"


def test_climax_reconcile_reverse_tick_supervision_and_guard_persistence(
    tmp_path: pathlib.Path,
) -> None:
    """Tick supervision triggers flatten-first climax reverse; state survives DuckDB restore."""
    sim = FaultInjectingAlpacaSim(session="RTH")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, shortable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "140.00")
    sim.open_position("NVDA", 10, "140.00")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(session="RTH"),
            "ALPACA_PA3": FaultInjectingAlpacaSim(session="RTH"),
        },
    )
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    guard.triggered = False

    # 1. Shallow low-volume pullback via Guard.on_price must NOT arm flatten-first reverse.
    execution._sync_guard_pyramid_metadata(
        guard,
        row_meta={
            "vwap_price": "140.50",
            "reconcile_level_px": "142.50",
            "favorable_r_multiple": "1.10",
            "vwap_extension_natr": "0.80",
            "climax_bar_vol_ratio": "1.20",
            "tod_rvol": "1.10",
            "climax_vol_zscore": "0.80",
            "rejection_wick_ratio": "0.15",
            "failed_continuation": False,
            "n_reconcile_events": 20,
            "reconcile_reversal_hit_rate": "0.60",
            "etb_available": True,
        },
    )
    sim.set_price("NVDA", "142.20")
    execution.drive_guard_price(guard, Decimal("142.20"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    assert guard.peak_reverse_armed is False
    assert guard.reverse_flatten is False
    assert guard.reconcile_reverse_decision is None

    # 2. Fail-closed safety checks (unprotected shares, drawdown breaker, rate budget).
    base_req = guard._build_extreme_volume_reconcile_input(Decimal("144.00"), "RTH")
    assert base_req is not None
    unsafe_dec = conv.evaluate_extreme_volume_reconcile_reverse(
        base_req.model_copy(update={"unprotected_shares_count": 1})
    )
    assert unsafe_dec.should_reverse is False
    assert unsafe_dec.blocked_reason == "UNPROTECTED_SHARES_PRESENT"

    # 3. True climax break fed via grand_market_ranking-style row_meta triggers via on_price tick.
    sim.advance(2)
    sim.set_price("NVDA", "144.00")
    execution._sync_guard_pyramid_metadata(
        guard,
        row_meta={
            "vwap_price": "139.00",
            "etb_available": True,
            "reversal_convergence": {
                "reversal_stage": "AT_DECISIVE_REVERSAL",
                "reconcile_level_px": "144.50",
                "vwap_dist_natr": "2.40",
                "wick_rejection_ratio": "0.45",
                "auto_reverse_ready": True,
            },
            "volume_breakpoint": {
                "bar_vol_ratio": "5.50",
                "tod_rvol": "4.20",
                "vol_zscore": "3.80",
            },
            "playback_scarcity": {
                "reconcile_events_n": 25,
                "shrunk_reconcile_hit_rate": "0.68",
            },
            "favorable_r_multiple": "2.80",
        },
    )
    guard.last_exit_check = 0.0
    execution.drive_guard_price(guard, Decimal("144.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    assert guard.peak_reverse_armed is True
    assert guard.reverse_flatten is True
    assert guard.triggered is True
    assert guard.reconcile_reverse_decision is not None
    assert guard.reconcile_reverse_decision["flatten_first"] is True
    assert guard.reconcile_reverse_decision["reverse_route"] == "DIRECT_SHORT_ETB"
    assert guard.reconcile_reverse_decision["unprotected_shares_count"] == 0

    # 4. Warm refresh (_merge_guard_runtime_state) AND cold DuckDB restart (restore_guards) parity.
    pos_map = {
        "ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")},
        "ALPACA_PA2": {},
        "ALPACA_PA3": {},
    }
    cold_restored = execution.restore_guards(farm, positions=pos_map, existing_guards=None)
    assert "NVDA" in cold_restored
    cold_g = cold_restored["NVDA"]
    assert cold_g.reverse_flatten is True
    assert cold_g.peak_reverse_armed is True
    assert cold_g.reconcile_reverse_decision is not None
    assert cold_g.reconcile_reverse_decision["reverse_route"] == "DIRECT_SHORT_ETB"
    assert cold_g.reconcile_context is not None
    pending: dict[str, execution.PendingReverseCandidate] = {}
    execution._restore_reverse_queue(farm, pending, now_utc=sim.now)
    assert not pending  # Window 1: never dispatch while the source is open.

    warm_restored = execution.restore_guards(
        farm, positions=pos_map, existing_guards={"NVDA": guard}
    )
    assert warm_restored["NVDA"].reconcile_reverse_decision == guard.reconcile_reverse_decision
    assert warm_restored["NVDA"].reconcile_context == guard.reconcile_context

    # 5. Non-ETB / OVERNIGHT routes cleanly to verified inverse ETFs.
    for sym, exp_inv in [
        ("NVDA", "NVDS"),
        ("SOXX", "SOXS"),
        ("QQQ", "SQQQ"),
        ("TSLA", "TSLQ"),
        ("MSTR", "MSTZ"),
    ]:
        inv_req = conv.ExtremeVolumeReconcileInput(
            symbol=sym,
            position_side="LONG",
            session="OVERNIGHT",
            current_price=Decimal("144.00"),
            vwap_price=Decimal("139.00"),
            reconcile_level_px=Decimal("144.50"),
            natr_pct=Decimal("0.015"),
            favorable_r_multiple=Decimal("2.80"),
            vwap_extension_natr=Decimal("2.40"),
            climax_bar_vol_ratio=Decimal("5.50"),
            tod_rvol=Decimal("4.20"),
            climax_vol_zscore=Decimal("3.80"),
            rejection_wick_ratio=Decimal("0.45"),
            failed_continuation=True,
            at_session_extreme=True,
            n_reconcile_events=25,
            reconcile_reversal_hit_rate=Decimal("0.68"),
            etb_available=False,
        )
        inv_dec = conv.evaluate_extreme_volume_reconcile_reverse(inv_req)
        assert inv_dec.should_reverse is True
        assert inv_dec.route_type == "INVERSE_HEDGE_ETF"
        assert inv_dec.resolved_symbol == exp_inv
        assert inv_dec.execution_side == "LONG"
        assert inv_dec.is_inverse_hedge is True
        assert inv_dec.rule_612_stop_distance_pct <= Decimal("0.0100")


def test_nvda_premarket_to_rth_pyramid_climax_reconcile_auto_reverse_lossless_exit_e2e_alpaca_sim(
    tmp_path: pathlib.Path,
) -> None:
    """E2E AlpacaSim: NVDA PM extreme-volume -> RTH pyramid -> climax reverse -> lossless exit."""
    pm_utc = datetime(2026, 11, 30, 13, 30, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    sim = FaultInjectingAlpacaSim(
        start=pm_utc,
        session="PRE_MARKET",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "NVDA",
        marginable=True,
        shortable=True,
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim.set_price("NVDA", "130.00")

    sim_pa2 = FaultInjectingAlpacaSim(start=pm_utc, session="PRE_MARKET")
    sim_pa3 = FaultInjectingAlpacaSim(start=pm_utc, session="PRE_MARKET")
    for s in (sim_pa2, sim_pa3):
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset(
            "NVDA",
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        s.set_price("NVDA", "130.00")

    manifest_dir = tmp_path / "manifests"
    _write_clean_tca_manifest(manifest_dir)
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": sim_pa2,
            "ALPACA_PA3": sim_pa3,
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "PRE_MARKET", publish=False)

    # 1. PM extreme-volume opportunity -> collared STOP_LIMIT entry plan.
    nvda_policy = conv.extract_asset_margin_policy(sim.get_asset("NVDA"), side="LONG")
    pm_opp = conv.evaluate_symbol_opportunity_confidence(_make_extreme_quality_input())
    pm_plan = pf.resolve_lane_entry_plan(
        {"ALPACA_PA1": lane},
        symbol="NVDA",
        side="LONG",
        session="PRE_MARKET",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            "NVDA": {
                "last_price": Decimal("130.00"),
                "natr_pct": Decimal("0.015"),
                "spread_bps": Decimal("8.0"),
                "asset_margin_policy": nvda_policy,
            }
        },
        signal=_make_signal(session="PRE_MARKET", entry_price=Decimal("130.00")),
        opportunity=pm_opp,
        symbol_lock=farm.symbol_lock,
        now_s=sim.now.timestamp(),
    )
    assert pm_plan is not None
    assert pm_plan.opportunity_leverage is not None
    assert pm_plan.opportunity_leverage.arm_rth_pyramid_on_open is True
    assert pm_plan.opportunity_leverage.protection_order_type == "STOP_LIMIT"
    assert pm_plan.opportunity_leverage.unprotected_shares_count == 0

    entry_res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("130.00"),
        natr_pct=Decimal("0.015"),
        session="PRE_MARKET",
        origin="FIRST_HINT",
        entry_plan=pm_plan,
        asset_margin_policy=nvda_policy,
        now_s=sim.now.timestamp(),
    )
    assert entry_res is not None
    initial_qty = int(entry_res["qty"])
    assert initial_qty >= 1
    assert entry_res["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == initial_qty

    # 2. Transition into RTH (11:00 ET), restore PM guard, attach native stop & pyramid.
    rth_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    for s in (sim, sim_pa2, sim_pa3):
        s.set_time(rth_utc)
    assert sim.market_session == "RTH"
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = execution.restore_guards(
        farm,
        positions={
            "ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
    )
    guard = guards["NVDA"]
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard.fetch()
    assert guard.child is not None

    sim.set_price("NVDA", "134.50")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("134.50"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    assert guard.lock_tier >= 1

    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    guard.target_vol_annual = Decimal("0.30")
    # Only the positive control models a venue allowing an IOC beside a working stop.
    sim.wash_trade_protection = False
    sim.replace_pending = "never"
    pyr = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("134.50"),
        spread_bps=Decimal("3.0"),
        macro_regime=1,
        conviction_score=Decimal("90"),
        realized_vol_annual=Decimal("0.22"),
        stress_vix_level=Decimal("16.0"),
    )
    sim.wash_trade_protection = True
    sim.replace_pending = "until_time_passes"
    assert pyr["ok"] is True, f"Expected pyramid ok, got {pyr}"
    assert pyr["total_qty_after"] > initial_qty
    cov_pyr = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_pyr["unprotected_shares_count"] == 0
    assert cov_pyr["natively_protected_shares"] == pyr["total_qty_after"]

    # 3. Climax volume spike -> tick supervision triggers reconcile flatten_first & SHORT Guard.
    sim.advance(2)
    sim.set_price("NVDA", "140.00")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("140.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()

    climax_px = guard.stop + Decimal("0.05")
    execution._sync_guard_pyramid_metadata(
        guard,
        row_meta={
            "vwap_price": "133.00",
            "etb_available": True,
            "reversal_convergence": {
                "reversal_stage": "AT_DECISIVE_REVERSAL",
                "reconcile_level_px": str(climax_px + Decimal("0.05")),
                "vwap_dist_natr": "2.50",
                "wick_rejection_ratio": "0.46",
                "auto_reverse_ready": True,
            },
            "volume_breakpoint": {
                "bar_vol_ratio": "5.60",
                "tod_rvol": "4.40",
                "vol_zscore": "3.90",
            },
            "playback_scarcity": {
                "reconcile_events_n": 25,
                "shrunk_reconcile_hit_rate": "0.68",
            },
            "favorable_r_multiple": "3.10",
        },
    )
    sim.advance(2)
    sim.set_price("NVDA", str(climax_px))
    guard.last_exit_check = 0.0
    guard.last_exit_submit_mono = 0.0
    execution.drive_guard_price(guard, climax_px, "RTH", trade_ts=sim.now, now_utc=sim.now)
    assert guard.reverse_flatten is True
    assert guard.reconcile_reverse_decision is not None
    assert guard.child is not None

    # Drive flatten-first exit tick so LONG is confirmed flat on broker before admitting SHORT.
    child_id = guard.child.id
    for _ in range(3):
        if sim.inspect_position("NVDA") is None:
            break
        guard.last_exit_check = 0.0
        guard.last_exit_submit_mono = 0.0
        sim.advance(2)
        execution.drive_guard_price(guard, climax_px, "RTH", trade_ts=sim.now, now_utc=sim.now)
    guard.fetch()
    guard.child = sim.get_order_by_id(child_id)
    assert guard.child.status.value in {"filled", "canceled"}
    assert sim.inspect_position("NVDA") is None

    # Sync ledger closed_at via restore_guards & enqueue PendingReverseCandidate.
    execution.restore_guards(
        farm,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        existing_guards={"NVDA": guard},
    )
    pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec_flat = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=sim.now,
    )
    assert rec_flat["closed_symbols"] == ["NVDA"]
    assert rec_flat["enqueued_reverses"] == ["NVDA"]
    assert pending_reverses["NVDA"].reverse_side == "SHORT"
    assert pending_reverses["NVDA"].reconcile_reverse_decision is not None
    assert pending_reverses["NVDA"].reconcile_reverse_decision["flatten_first"] is True

    # 4. Advance past cooldown and admit opposite SHORT Guard with native stop -> lossless exit.
    for s in (sim, sim_pa2, sim_pa3):
        s.advance(61)
        s.set_price("NVDA", "137.00")
    rev_guards: dict[str, execution.Guard] = {}
    ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=_FakeDataClient({"NVDA": (136.98, 137.02)}, sim.now),
        trade=SimpleNamespace(symbol="NVDA", price=137.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=rev_guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        now_utc=sim.now,
    )
    assert ok_rev is True, f"Expected AUTO_REVERSE_DISPATCHED, got {reason_rev}"
    assert reason_rev == "AUTO_REVERSE_DISPATCHED"
    short_guard = rev_guards["NVDA"]
    assert short_guard.side == "SHORT"
    assert short_guard.child is not None
    assert short_guard.reconcile_reverse_decision is not None
    assert (
        short_guard.reconcile_reverse_decision["reverse_trailing_policy"]
        == "4_TIER_LOSSLESS_PROGRESSIVE"
    )
    rev_acct = short_guard.lane.account
    rev_sim = farm.lanes[rev_acct].trading_client
    rev_positions = {
        acct: ({"NVDA": rev_sim.get_open_position("NVDA")} if acct == rev_acct else {})
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    cov_rev = execution.build_lossless_coverage_record(
        farm,
        rev_guards,
        rev_positions,
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_rev["unprotected_shares_count"] == 0

    # Price drops favorably on SHORT leg -> progressive lossless trailing ratchets stop into profit
    # -> rebound triggers native stop exit with zero unprotected gap.
    rev_sim.set_time(sim.now + timedelta(seconds=2))
    rev_sim.set_price("NVDA", "132.50")
    short_guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(
        short_guard, Decimal("132.50"), "RTH", trade_ts=rev_sim.now, now_utc=rev_sim.now
    )
    rev_sim.complete_replace()
    short_guard.fetch()
    assert short_guard.lock_tier >= 1
    assert short_guard.stop < Decimal("137.00")

    exit_px = short_guard.stop + Decimal("0.05")
    rev_sim.advance(2)
    rev_sim.set_price("NVDA", str(exit_px))
    short_guard.last_exit_check = 0.0
    short_guard.last_exit_submit_mono = 0.0
    execution.drive_guard_price(
        short_guard, exit_px, "RTH", trade_ts=rev_sim.now, now_utc=rev_sim.now
    )
    short_guard.fetch()
    assert rev_sim.inspect_position("NVDA") is None
    cov_flat = execution.build_lossless_coverage_record(
        farm,
        {},
        {"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=rev_sim.now,
        last_feed_trade={DataFeed.SIP: rev_sim.now},
    )
    assert cov_flat["unprotected_shares_count"] == 0


@pytest.fixture
def decisive_climax_request() -> conv.ExtremeVolumeReconcileInput:
    return conv.ExtremeVolumeReconcileInput.model_validate(
        {
            "symbol": "NVDA",
            "position_side": "LONG",
            "session": "RTH",
            "current_price": "144",
            "vwap_price": "139",
            "reconcile_level_px": "144.50",
            "natr_pct": "0.015",
            "favorable_r_multiple": "2.80",
            "vwap_extension_natr": "2.40",
            "climax_bar_vol_ratio": "5.50",
            "tod_rvol": "4.20",
            "climax_vol_zscore": "3.80",
            "rejection_wick_ratio": "0.45",
            "failed_continuation": True,
            "at_session_extreme": True,
            "n_reconcile_events": 25,
            "reconcile_reversal_hit_rate": "0.68",
            "etb_available": True,
        }
    )


def test_unfilled_parent_never_journals_a_climax_reverse(
    tmp_path: pathlib.Path, decisive_climax_request: conv.ExtremeVolumeReconcileInput
) -> None:
    clients = {acct: FaultInjectingAlpacaSim(auto_fill=False) for acct in pf.ALPACA_LANE_PROFILES}
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    lane = farm.lanes["ALPACA_PA1"]
    guard = execution.Guard(
        lane=lane,
        client_id="unfilled-entry",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("137.20"),
        stop=Decimal("137.20"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=SimpleNamespace(filled_qty="0"),
        child=None,
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id) VALUES (?)", [guard.client_id]
        )
    armed, decision, candidate = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        decisive_climax_request
    )
    assert decision.should_reverse  # Market evidence qualifies; broker fill does not.
    assert not armed and candidate is None and not guard.reverse_flatten
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute("SELECT reverse_queue_state FROM paper_entry_decisions").fetchall() == [
            (None,)
        ]


def test_reverse_restart_after_exit_and_during_inflight_order(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    decisive_climax_request: conv.ExtremeVolumeReconcileInput,
) -> None:
    now = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    clients = {
        acct: FaultInjectingAlpacaSim(start=now, auto_fill=False)
        for acct in pf.ALPACA_LANE_PROFILES
    }
    for client in clients.values():
        client.set_asset("NVDA", shortable=True, marginable=True)
        client.set_price("NVDA", "144")
    sim = clients["ALPACA_PA1"]
    sim.open_position("NVDA", 10, "140")
    _write_clean_tca_manifest(tmp_path)
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=now)
    armed, _, _ = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        decisive_climax_request, now_utc=now
    )
    assert armed
    # Broker finishes flattening before the process can enqueue the opposite leg.
    for order in sim.inspect_orders("open", "NVDA"):
        sim.external_cancel(order.id)
    sim.open_position("NVDA", -10, "144")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    positions = runner.refresh_accounts(farm, now, "RTH", publish=False)
    assert not execution.restore_guards(farm, positions)
    pending: dict[str, execution.PendingReverseCandidate] = {}
    execution._restore_reverse_queue(farm, pending, now_utc=now)
    assert pending["NVDA"].source_client_id == guard.client_id
    assert pending["NVDA"].reverse_side == "SHORT"
    for client in clients.values():
        client.fail_next("submit_order", "timeout", applied=True)
    with pytest.raises(TimeoutError, match="submit_order"):
        execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=tmp_path,
            data=_FakeDataClient({"NVDA": (143.98, 144.02)}, now),
            trade=SimpleNamespace(symbol="NVDA", price=144, timestamp=now),
            feed=DataFeed.SIP,
            session="RTH",
            guards={},
            pending_reverses=pending,
            reentry_cooldowns={},
            now_utc=now,
        )

    # Ambiguous ACK, no fill yet: reconstruct from the order journal, not a new submission.
    class SimClock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> SimClock:
            return cls.fromtimestamp(now.timestamp(), tz=tz)

    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    positions = runner.refresh_accounts(farm, now, "RTH", publish=False)
    with monkeypatch.context() as patch:
        patch.setattr(execution, "datetime", SimClock)
        guards = execution.restore_guards(farm, positions)
    pending.clear()
    execution._restore_reverse_queue(farm, pending, now_utc=now)
    assert not pending
    orders = [
        o
        for c in clients.values()
        for o in c.inspect_orders("all")
        if o.client_order_id.startswith("noesis-rev-")
    ]
    assert len(orders) == 1 and orders[0].status.value in {"new", "accepted"}
    reverse = guards["NVDA"]
    assert reverse.parent.id == orders[0].id and reverse.side == "SHORT"
    assert reverse.reconcile_reverse_decision == guard.reconcile_reverse_decision
    assert reverse.reverse_scan_decision == {
        "source_account": guard.lane.account,
        "source_client_id": guard.client_id,
        "generated_at_utc": None,
        "scan_age_seconds": None,
        "tags": ["scan age"],
    }
    reverse.lane.trading_client.fill(orders[0].id, "144")
    reverse.fetch()
    positions = runner.refresh_accounts(farm, now, "RTH", publish=False)
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now)
    coverage = execution.build_lossless_coverage_record(
        farm, guards, positions, session="RTH", now_utc=now, last_feed_trade={DataFeed.SIP: now}
    )
    assert coverage["natively_protected_shares"] > 0 and coverage["unprotected_shares_count"] == 0


def test_after_hours_non_etb_climax_reconcile_routes_inverse_etf_with_24x5_protection(
    tmp_path: pathlib.Path,
) -> None:
    """Non-ETB AH climax reconcile triggers flatten-first -> NVDS with 24/5 collared stop."""
    ah_utc = datetime(2026, 11, 30, 22, 0, tzinfo=UTC)  # 17:00 ET AFTER_HOURS
    sim = FaultInjectingAlpacaSim(
        start=ah_utc,
        session="AFTER_HOURS",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, shortable=False, margin_requirement_long="25")
    sim.set_asset("NVDS", marginable=False, shortable=False, margin_requirement_long="100")
    sim.set_price("NVDA", "140.00")
    sim.set_price("NVDS", "20.00")
    sim.open_position("NVDA", 20, "140.00")

    sim_pa2 = FaultInjectingAlpacaSim(start=ah_utc, session="AFTER_HOURS")
    sim_pa3 = FaultInjectingAlpacaSim(start=ah_utc, session="AFTER_HOURS")
    for s in (sim_pa2, sim_pa3):
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset("NVDA", marginable=True, shortable=False, margin_requirement_long="25")
        s.set_asset("NVDS", marginable=False, shortable=False, margin_requirement_long="100")
        s.set_price("NVDA", "140.00")
        s.set_price("NVDS", "20.00")

    manifest_dir = tmp_path / "manifests"
    _write_clean_tca_manifest(manifest_dir)
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={"ALPACA_PA1": sim, "ALPACA_PA2": sim_pa2, "ALPACA_PA3": sim_pa3},
    )
    runner.refresh_accounts(farm, sim.now, "AFTER_HOURS", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="AFTER_HOURS", now_utc=sim.now
    )
    guard.triggered = False

    climax_req = conv.ExtremeVolumeReconcileInput(
        symbol="NVDA",
        position_side="LONG",
        session="AFTER_HOURS",
        current_price=Decimal("145.00"),
        vwap_price=Decimal("139.00"),
        reconcile_level_px=Decimal("145.50"),
        natr_pct=Decimal("0.015"),
        favorable_r_multiple=Decimal("3.00"),
        vwap_extension_natr=Decimal("2.50"),
        climax_bar_vol_ratio=Decimal("5.50"),
        tod_rvol=Decimal("4.20"),
        climax_vol_zscore=Decimal("3.80"),
        rejection_wick_ratio=Decimal("0.48"),
        failed_continuation=True,
        at_session_extreme=True,
        n_reconcile_events=25,
        reconcile_reversal_hit_rate=Decimal("0.68"),
        etb_available=False,
    )
    sim.set_price("NVDA", "145.00")
    ok, dec, _ = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        climax_req,
        now_utc=sim.now,
        drawdown_breaker=guard.lane.breaker,
        rate_budget=guard.lane.rate_budget,
        now_s=sim.now.timestamp(),
    )
    assert ok is True
    assert dec.route_type == "INVERSE_HEDGE_ETF"
    assert dec.resolved_symbol == "NVDS"
    assert dec.execution_side == "LONG"
    assert dec.rule_612_stop_distance_pct <= Decimal("0.0150")

    for _ in range(4):
        if sim.inspect_position("NVDA") is None:
            break
        guard.last_exit_check = 0.0
        guard.last_exit_submit_mono = 0.0
        sim.advance(2)
        execution.drive_guard_price(
            guard, Decimal("145.00"), "AFTER_HOURS", trade_ts=sim.now, now_utc=sim.now
        )
    assert sim.inspect_position("NVDA") is None

    execution.restore_guards(
        farm,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        existing_guards={"NVDA": guard},
    )
    pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        session="AFTER_HOURS",
        now_utc=sim.now,
    )
    assert rec["enqueued_reverses"] == ["NVDS"]
    assert pending_reverses["NVDS"].reverse_side == "LONG"
    assert pending_reverses["NVDS"].reconcile_reverse_decision is not None

    for s in (sim, sim_pa2, sim_pa3):
        s.advance(61)
        s.set_price("NVDS", "20.00")
    rev_guards: dict[str, execution.Guard] = {}
    ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=_FakeDataClient({"NVDS": (19.99, 20.01)}, sim.now),
        trade=SimpleNamespace(symbol="NVDS", price=20.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="AFTER_HOURS",
        guards=rev_guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        now_utc=sim.now,
    )
    assert ok_rev is True, f"Expected AUTO_REVERSE_DISPATCHED, got {reason_rev}"
    nvds_guard = rev_guards["NVDS"]
    assert nvds_guard.side == "LONG"
    assert nvds_guard.lane.supervised_stops
    rev_acct = nvds_guard.lane.account
    rev_sim = farm.lanes[rev_acct].trading_client
    rev_positions = {
        acct: ({"NVDS": rev_sim.get_open_position("NVDS")} if acct == rev_acct else {})
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    cov_ah = execution.build_lossless_coverage_record(
        farm,
        rev_guards,
        rev_positions,
        session="AFTER_HOURS",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_ah["unprotected_shares_count"] == 0
    assert cov_ah["synthetically_supervised_shares"] > 0


def _build_synthetic_prewall_1m_bars(symbol: str = "NVDA") -> pl.DataFrame:
    """Build deterministic causal 1m bars on 2026-10-14..2026-10-15 with PM ignition & climax."""
    rows: list[dict[str, Any]] = []

    def _add_bar(
        ts_ny_iso: str, opn: float, high: float, low: float, close: float, vol: float
    ) -> None:
        dt_utc = datetime.fromisoformat(ts_ny_iso).astimezone(UTC)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": int(dt_utc.timestamp()) * 1_000_000_000,
                "o": opn,
                "h": high,
                "l": low,
                "c": close,
                "v": vol,
            }
        )

    # Day 1 (2026-10-14): establish 1D prior bar & baseline PM/RTH volume.
    pm_start_d1 = datetime.fromisoformat("2026-10-14T08:00:00-04:00")
    for m in range(90):
        ts = pm_start_d1 + timedelta(minutes=m)
        px = 100.0 + m * 0.002
        _add_bar(ts.isoformat(), px, px + 0.08, px - 0.08, px + 0.01, 1000.0)

    rth_start_d1 = datetime.fromisoformat("2026-10-14T09:30:00-04:00")
    for m in range(390):
        ts = rth_start_d1 + timedelta(minutes=m)
        px = 100.2 + m * 0.001
        _add_bar(ts.isoformat(), px, px + 0.12, px - 0.10, px + 0.02, 2000.0)

    # Day 2 (2026-10-15): PRE_MARKET warmup (08:00-08:44 ET), then extreme-volume PM ignition
    # followed by sustained +3R rally, then RTH climax extension & reconcile breakdown.
    pm_start_d2 = datetime.fromisoformat("2026-10-15T08:00:00-04:00")
    for m in range(45):
        ts = pm_start_d2 + timedelta(minutes=m)
        px = 100.0 + m * 0.02
        _add_bar(ts.isoformat(), px, px + 0.10, px - 0.08, px + 0.02, 1000.0)

    # 08:45..09:29 ET: strong PM ignition at m=45..47, ramping +5.5% (+3.6R under 1.50% PM stop).
    for m in range(45, 90):
        ts = pm_start_d2 + timedelta(minutes=m)
        if m == 45:
            _add_bar(ts.isoformat(), 101.60, 102.30, 101.55, 102.25, 25000.0)
        elif m < 65:
            base = 102.25 + (m - 45) * 0.25
            _add_bar(ts.isoformat(), base, base + 0.30, base - 0.05, base + 0.24, 6000.0)
        else:
            base = 107.25 + (m - 65) * 0.02
            _add_bar(ts.isoformat(), base, base + 0.12, base - 0.08, base + 0.02, 2500.0)

    # RTH (09:30..11:30 ET): steady climb to 112.0, climax exhaustion spike with upper wick,
    # then reconcile break down to 108.0 (> +2R reversal).
    rth_start_d2 = datetime.fromisoformat("2026-10-15T09:30:00-04:00")
    for m in range(120):
        ts = rth_start_d2 + timedelta(minutes=m)
        if m < 45:
            base = 107.80 + m * 0.09
            _add_bar(ts.isoformat(), base, base + 0.15, base - 0.06, base + 0.09, 2500.0)
        elif m == 45:
            # Climax candle: huge volume spike, extended well above VWAP/NATR, 0.50 upper wick.
            _add_bar(ts.isoformat(), 112.00, 114.40, 111.80, 113.10, 80000.0)
        elif m == 46:
            # Reconcile break below EMA5_1m and climax close.
            _add_bar(ts.isoformat(), 113.05, 113.10, 111.10, 111.20, 15000.0)
        else:
            base = max(106.5, 111.20 - (m - 46) * 0.10)
            _add_bar(ts.isoformat(), base + 0.05, base + 0.10, base - 0.12, base - 0.08, 3000.0)

    return pl.DataFrame(rows)


def _make_nvda_signal(**overrides: Any) -> conv.ConvictionSignalInput:
    base: dict[str, Any] = {
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "as_of_ns": PREWALL_NS,
        "sec_accepted_ns": PREWALL_NS - 600_000_000_000,
        "prewall_cutoff_date": "2026-10-15",
        "enforce_prewall": True,
        "research_conviction_score": Decimal("90.00"),
        "thesis_horizon": "LONG_TERM_COMPOUNDER",
        "side": "LONG",
        "realized_vol_annual": Decimal("0.22"),
        "target_vol_annual": Decimal("0.30"),
        "macro_regime": 1,
        "crash_detected": False,
        "stress_vix_level": Decimal("16.0"),
        "etb_available": True,
        "session": "RTH",
        "natr_pct": Decimal("0.015"),
        "entry_price": Decimal("130.00"),
        "equity_usd": Decimal("100000"),
        "hold_days_estimate": 5,
    }
    base.update(overrides)
    return conv.ConvictionSignalInput.model_validate(base)


def test_risk_kernel_sha256_preserved_for_adr0040() -> None:
    """ADR-0040 leaves src/tier0_sota/risk.py byte-identical and enforces strict Pydantic guards."""
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert conv.RISK_KERNEL_SHA256 == EXPECTED_RISK_SHA256

    assert Decimal("15") == conv.DEFAULT_SCARCITY_PRIOR_STRENGTH
    assert Decimal("0.80") == conv.DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN
    assert Decimal("82.00") == conv.DEFAULT_MAX_LEVERAGE_QUALITY_MIN
    assert conv.DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE == 8
    assert Decimal("3.50") == conv.DEFAULT_CLIMAX_VOL_RATIO_MIN
    assert Decimal("5.00") == conv.DEFAULT_CLIMAX_HIGH_CONVICTION_VOL_RATIO
    assert Decimal("0.35") == conv.DEFAULT_CLIMAX_WICK_REJECTION_MIN
    assert Decimal("2.00") == conv.DEFAULT_CLIMAX_EXTENSION_R_MIN
    assert Decimal("2.00") == conv.DEFAULT_CLIMAX_EXTENSION_NATR_MIN
    assert Decimal("0.55") == conv.DEFAULT_RECONCILE_CONFIDENCE_MIN

    with pytest.raises(ValidationError):
        conv.SymbolPlaybackQualityInput.model_validate(
            {"symbol": "NVDA", "unexpected_extra_field": 1}
        )
    with pytest.raises(ValueError, match="Post-wall"):
        conv.SymbolPlaybackQualityInput(symbol="NVDA", prewall_cutoff_date="2026-10-16")
    with pytest.raises(ValidationError):
        conv.ExtremeVolumeReconcileInput.model_validate(
            {
                "symbol": "NVDA",
                "position_side": "LONG",
                "current_price": Decimal("140"),
                "vwap_price": Decimal("135"),
                "reconcile_level_px": Decimal("141"),
                "live_execution_enabled": True,
            }
        )


def test_playback_features_never_read_a_later_bar() -> None:
    """Rewriting every bar after a cut leaves each feature up to the cut as it was."""
    bars = _build_synthetic_prewall_1m_bars("NVDA")
    feat = disc.build_causal_mtf_playback_features(bars, symbol="NVDA")
    for name in ("5m", "15m", "1h", "1D"):
        known = feat.drop_nulls(f"iv_close_ns_{name}")
        assert known.height and (known[f"iv_close_ns_{name}"] <= known["t_close_ns"]).all(), name
    # The first bar after each cut ends a bar of 5 minutes, of 15 minutes and of one hour.
    for cut_et in ("2026-10-14T10:58:00-04:00", "2026-10-15T08:58:00-04:00"):
        past = pl.col("t_ns") <= int(datetime.fromisoformat(cut_et).timestamp()) * 1_000_000_000
        rewritten = bars.with_columns(
            pl.when(past).then(pl.col(k)).otherwise(pl.col(k) * 1.37) for k in "ohlcv"
        )
        after = disc.build_causal_mtf_playback_features(rewritten, symbol="NVDA")
        assert after.filter(past).equals(feat.filter(past))
        assert not after.equals(feat)


@pytest.mark.parametrize(
    ("up", "down", "turn"), [("ohlc", "olhc", "10:17"), ("chlo", "clho", "10:18")]
)
def test_a_falling_market_is_played_back_like_a_rising_one(up: str, down: str, turn: str) -> None:
    """Two days turned upside down give the same events at the same minutes, on the other side."""
    bars = _build_synthetic_prewall_1m_bars("NVDA")
    # A quarter of the moves: the climax passes its volatility limit, not that of two stops.
    # With open and close swapped it closes against its move, which alone confirms nothing.
    rising, falling = (
        [
            (e["event_kind"], e["direction"], e["signal_bar_close_ns"])
            for e in disc.evaluate_symbol_mtf_volume_playback(
                bars.with_columns(
                    (100.0 + scale * (pl.col(a) - 100.0)).alias(b)
                    for a, b in zip("ohlc", names, strict=True)
                ),
                symbol="NVDA",
                return_events=True,
                fit_end_date="2026-10-15",
                allow_holdout_events=True,
            )["events"]
        ]
        for scale, names in ((0.25, up), (-0.25, down))
    )
    other = {"LONG": "SHORT", "SHORT": "LONG"}
    assert falling == [(kind, other[side], ns) for kind, side, ns in rising]
    assert {e[:2] for e in falling} == {("IGNITION", "SHORT"), ("REVERSAL", "LONG")}
    # The climax bar closes at 10:16 and does not confirm the reversal. A later bar does.
    turn_ns = int(datetime.fromisoformat(f"2026-10-15T{turn}-04:00").timestamp()) * 1_000_000_000
    assert [ns for kind, _, ns in falling if kind == "REVERSAL"] == [turn_ns]
    # Every fifth minute counts, 6 before the open and 12 in the hour after it, and one reversal.
    assert len(falling) == 6 + 12 + 1


def test_playback_regular_hours_are_those_of_new_york() -> None:
    """Regular hours run from 09:30 to 16:00. The bar that begins at 16:00 is after hours."""
    bars = _build_synthetic_prewall_1m_bars("NVDA")
    four = int(datetime.fromisoformat("2026-10-14T16:00:00-04:00").timestamp()) * 1_000_000_000
    last = bars.filter(pl.col("t_ns") == four - disc.BAR_DURATION_NS)
    bars = pl.concat([bars, last.with_columns(pl.lit(four).alias("t_ns"))]).sort("t_ns")
    feat = disc.build_causal_mtf_playback_features(bars, symbol="NVDA")
    session = dict(feat.select(pl.col("ts_ny").dt.to_string("%d %H:%M"), "sess").iter_rows())
    edges = [session[f"14 {minute}"] for minute in ("09:29", "09:30", "15:59", "16:00")]
    assert edges == ["PRE_MARKET", "RTH", "RTH", "AFTER_HOURS"]


def test_causal_mtf_volume_playback_prewall_pit_and_scarcity() -> None:
    """Causal Polars 1m..1D playback computes PM/RTH ignition, climax breaks & PIT walls."""
    df = _build_synthetic_prewall_1m_bars("NVDA")
    res = disc.evaluate_symbol_mtf_volume_playback(df, symbol="NVDA")

    assert res["symbol"] == "NVDA"
    assert res["prewall_cutoff_date"] == "2026-10-15"
    assert res["intervals_available_count"] == 5
    assert res["intervals_available_session_median"] >= 4.0
    assert res["n_ignition_events"] >= 1
    assert res["premarket_ignition_events"] >= 1
    assert 0.5 <= res["ignition_1r_hit_rate"] <= 1.0
    assert res["ignition_stop_survival_rate"] > 0.0
    assert res["n_reconcile_events"] >= 1
    assert res["reconcile_reversal_hit_rate"] == 1.0
    assert res["scarcity_flag"] is (
        res["n_ignition_events"] < 8 or res["intervals_available_count"] < 3
    )

    # Causal PM-only prefix sees PM ignition & 100% Rule-612 stop survival prior to RTH climax.
    pm_end_ns = (
        int(datetime.fromisoformat("2026-10-15T09:29:00-04:00").astimezone(UTC).timestamp())
        * 1_000_000_000
    )
    pm_only_res = disc.evaluate_symbol_mtf_volume_playback(
        df.filter(pl.col("t_ns") <= pm_end_ns), symbol="NVDA"
    )
    assert pm_only_res["premarket_ignition_events"] >= 1
    assert pm_only_res["premarket_ignition_events"] <= res["premarket_ignition_events"]
    assert pm_only_res["ignition_1r_hit_rate"] > 0.0
    assert pm_only_res["ignition_stop_survival_rate"] == 1.0

    # Scarce 3-bar microcap fixture (08:00..08:02 ET) has no completed 5m/15m/1h/1D bars -> 1 iv.
    scarce_df = df.head(3).with_columns(pl.lit("KRSA").alias("symbol"))
    scarce_res = disc.evaluate_symbol_mtf_volume_playback(scarce_df, symbol="KRSA")
    assert scarce_res["symbol"] == "KRSA"
    assert scarce_res["intervals_available_count"] == 1
    assert scarce_res["scarcity_flag"] is True

    # Post-wall bar close (> 2026-10-15T23:59:59.999999999Z) must fail closed.
    postwall_bar = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "t_ns": POSTWALL_NS,
                "o": 110.0,
                "h": 110.5,
                "l": 109.8,
                "c": 110.2,
                "v": 5000.0,
            }
        ]
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(pl.concat([df, postwall_bar]), symbol="NVDA")


def test_scarcity_empirical_bayes_penalizes_thin_history_and_unlocks_nvda_max_auto_leverage(
    tmp_path: pathlib.Path,
) -> None:
    """EB shrinkage (k_prior=15) penalizes thin symbols and unlocks NVDA max auto-leverage."""
    # 1. Scarce recent microcap with noisy 100% win rate on only n=2 events -> penalized.
    scarce_inp = conv.SymbolPlaybackQualityInput(
        symbol="KRSA",
        side="LONG",
        session="PRE_MARKET",
        spread_bps=Decimal("18.0"),
        dollar_vol_usd=Decimal("8000000"),
        natr_pct=Decimal("0.025"),
        mtf_alignment_score=Decimal("88.0"),
        intervals_available_count=2,
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.5"),
        vol_zscore=Decimal("3.4"),
        move_from_open_pct=Decimal("3.0"),
        n_ignition_events=2,
        n_reconcile_events=0,
        ignition_1r_hit_rate=Decimal("1.00"),
        ignition_stop_survival_rate=Decimal("1.00"),
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("80.0"),
    )
    scarce_conf = conv.evaluate_symbol_opportunity_confidence(scarce_inp)
    assert scarce_conf.scarcity_penalized is True
    assert scarce_conf.scarcity_weight == (Decimal("2") / Decimal("17")).quantize(
        Decimal("0.000001")
    )
    assert scarce_conf.interval_coverage == Decimal("0.400000")
    assert scarce_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"

    scarce_sig = _make_nvda_signal(symbol="KRSA", session="PRE_MARKET", natr_pct=Decimal("0.025"))
    scarce_dec = conv.resolve_quality_confidence_auto_leverage(scarce_sig, scarce_conf)
    assert scarce_dec.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert scarce_dec.risk_per_trade_pct == Decimal("0.002500")
    assert scarce_dec.single_tranche_notional_pct == Decimal("0.1000")
    assert scarce_dec.arm_house_money_pyramid is False
    assert scarce_dec.arm_rth_pyramid_on_open is False

    # 2. Liquid NVDA extreme-volume ignition -> unlocks MAX_AUTO_LEVERAGE_EXTREME_VOLUME.
    nvda_pm_inp = conv.SymbolPlaybackQualityInput(
        symbol="NVDA",
        side="LONG",
        session="PRE_MARKET",
        spread_bps=Decimal("10.0"),
        dollar_vol_usd=Decimal("45000000"),
        natr_pct=Decimal("0.015"),
        mtf_alignment_score=Decimal("92.0"),
        intervals_available_count=5,
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.2"),
        vol_zscore=Decimal("3.5"),
        move_from_open_pct=Decimal("2.8"),
        n_ignition_events=145,
        n_reconcile_events=12,
        ignition_1r_hit_rate=Decimal("0.64"),
        ignition_stop_survival_rate=Decimal("0.88"),
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("90.0"),
    )
    nvda_pm_conf = conv.evaluate_symbol_opportunity_confidence(nvda_pm_inp)
    assert nvda_pm_conf.scarcity_penalized is False
    assert nvda_pm_conf.early_extreme_volume_confirmed is True
    assert nvda_pm_conf.confidence_score >= conv.DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN
    assert nvda_pm_conf.opportunity_quality_score >= conv.DEFAULT_MAX_LEVERAGE_QUALITY_MIN
    assert nvda_pm_conf.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"

    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000", multiplier="4"))
    nvda_policy = conv.extract_asset_margin_policy(_make_asset("NVDA"), side="LONG")

    pm_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_nvda_signal(session="PRE_MARKET"),
        nvda_pm_conf,
        margin_snapshot=snap,
        asset_policy=nvda_policy,
        prefer_etf_proxy=False,
    )
    assert pm_dec.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert pm_dec.arm_rth_pyramid_on_open is True
    assert pm_dec.arm_house_money_pyramid is False
    assert pm_dec.protection_order_type == "STOP_LIMIT"
    assert pm_dec.stop_limit_collar_bps == Decimal("25.0")
    assert pm_dec.rule_612_stop_distance_pct <= Decimal("0.0150")
    assert pm_dec.single_tranche_notional_pct <= Decimal("1.00")
    assert pm_dec.target_cumulative_notional_mult <= Decimal("2.00")
    assert pm_dec.worst_case_tranche_loss_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert pm_dec.unprotected_shares_count == 0
    assert pm_dec.paper_only is True and pm_dec.live_execution_enabled is False

    # RTH unlocks 4.00x target house-money pyramid on 1x marginable NVDA.
    nvda_rth_conf = conv.evaluate_symbol_opportunity_confidence(
        nvda_pm_inp.model_copy(update={"session": "RTH"})
    )
    rth_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_nvda_signal(session="RTH"),
        nvda_rth_conf,
        margin_snapshot=snap,
        asset_policy=nvda_policy,
        prefer_etf_proxy=False,
    )
    assert rth_dec.arm_house_money_pyramid is True
    assert rth_dec.rth_pyramid_target_mult == Decimal("4.0000")
    assert rth_dec.target_cumulative_notional_mult == Decimal("4.0000")
    assert rth_dec.rule_612_stop_distance_pct <= Decimal("0.0200")

    # Stage-1 leveraged ETF proxy (NVDL/SOXL) never stacks margin > 1.00x.
    etf_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_nvda_signal(session="RTH"),
        nvda_rth_conf,
        margin_snapshot=snap,
        prefer_etf_proxy=True,
    )
    assert etf_dec.is_leveraged_or_inverse is True
    assert etf_dec.target_cumulative_notional_mult == Decimal("1.00")
    assert etf_dec.rth_pyramid_target_mult == Decimal("1.00")
    assert etf_dec.arm_house_money_pyramid is False

    # 3. Scanner First-Hint additive enrichment + PaperFarm resolve_lane_entry_plan wiring.
    top_fh, _top_anoms, _fh_summary = scanner.compute_first_hint_unusual_volume_movers(
        [
            {
                "symbol": "NVDA",
                "session": "PRE_MARKET",
                "last_price": 130.0,
                "daily_change_pct": 2.8,
                "move_from_open_pct": 2.8,
                "dollar_vol": 45_000_000.0,
                "spread_bps": 10.0,
                "tod_rvol": 3.2,
                "bar_vol_ratio": 4.2,
                "vol_buildup_ratio": 2.4,
                "vol_zscore": 3.5,
                "mtf_summary": {"mtf_alignment_score": 92.0, "intervals_available_count": 5},
                "macro_regime": 1,
                "stress_vix_level": 16.0,
            },
            {
                "symbol": "KRSA",
                "session": "PRE_MARKET",
                "last_price": 14.0,
                "daily_change_pct": 3.0,
                "move_from_open_pct": 3.0,
                "dollar_vol": 8_000_000.0,
                "spread_bps": 18.0,
                "tod_rvol": 3.2,
                "bar_vol_ratio": 4.5,
                "vol_buildup_ratio": 2.1,
                "vol_zscore": 3.4,
                "mtf_summary": {"mtf_alignment_score": 88.0, "intervals_available_count": 2},
                "macro_regime": 1,
                "stress_vix_level": 16.0,
            },
        ],
        historical_edge_by_symbol={
            "NVDA": {
                "n_ignition_events": 145,
                "n_reconcile_events": 12,
                "ignition_1r_hit_rate": 0.64,
                "ignition_stop_survival_rate": 0.88,
                "research_conviction_score": 90.0,
            },
            "KRSA": {
                "n_ignition_events": 2,
                "n_reconcile_events": 0,
                "ignition_1r_hit_rate": 1.0,
                "ignition_stop_survival_rate": 1.0,
                "research_conviction_score": 80.0,
            },
        },
    )
    by_sym = {row["symbol"]: row for row in top_fh}
    assert by_sym["NVDA"]["scarcity_penalized"] is False
    assert by_sym["NVDA"]["recommended_auto_leverage_tier"] == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert by_sym["NVDA"]["early_extreme_volume_confirmed"] is True
    assert by_sym["KRSA"]["scarcity_penalized"] is True
    assert by_sym["KRSA"]["recommended_auto_leverage_tier"] == "SCARCE_OR_LOW_CONFIDENCE"

    sim = FaultInjectingAlpacaSim(session="RTH")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(session="RTH"),
            "ALPACA_PA3": FaultInjectingAlpacaSim(session="RTH"),
        },
    )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="NVDA",
        side="LONG",
        session="RTH",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            "NVDA": {
                "last_price": Decimal("130.00"),
                "natr_pct": Decimal("0.015"),
                "spread_bps": Decimal("4.0"),
                "asset_margin_policy": nvda_policy,
            }
        },
        signal=_make_nvda_signal(session="RTH"),
        opportunity=nvda_rth_conf,
        symbol_lock=farm.symbol_lock,
    )
    assert plan is not None
    assert plan.opportunity_leverage is not None
    assert plan.opportunity_leverage.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert plan.opportunity_leverage.unprotected_shares_count == 0
    assert plan.paper_only is True and plan.live_execution_enabled is False


def test_extreme_volume_climax_reconcile_reverse_rejects_shallow_pullback_and_triggers_flatten_first(  # noqa: E501
    tmp_path: pathlib.Path,
) -> None:
    """Reject shallow low-volume pullbacks; trigger flatten_first only on true climax breaks."""
    sim = FaultInjectingAlpacaSim(session="RTH")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, shortable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "140.00")
    sim.open_position("NVDA", 10, "140.00")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(session="RTH"),
            "ALPACA_PA3": FaultInjectingAlpacaSim(session="RTH"),
        },
    )
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    guard.triggered = True

    # 1. Shallow low-volume pullback must NOT arm flatten-first reverse.
    shallow_req = conv.ExtremeVolumeReconcileInput(
        symbol="NVDA",
        position_side="LONG",
        session="RTH",
        current_price=Decimal("142.20"),
        vwap_price=Decimal("140.50"),
        reconcile_level_px=Decimal("142.50"),
        natr_pct=Decimal("0.015"),
        favorable_r_multiple=Decimal("1.10"),
        vwap_extension_natr=Decimal("0.80"),
        climax_bar_vol_ratio=Decimal("1.20"),
        tod_rvol=Decimal("1.10"),
        climax_vol_zscore=Decimal("0.80"),
        rejection_wick_ratio=Decimal("0.15"),
        failed_continuation=False,
        n_reconcile_events=20,
        reconcile_reversal_hit_rate=Decimal("0.60"),
        etb_available=True,
    )
    ok_shallow, dec_shallow, cand_shallow = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        shallow_req, now_utc=sim.now
    )
    assert ok_shallow is False
    assert dec_shallow.should_reverse is False
    assert dec_shallow.route_type == "BLOCKED"
    assert dec_shallow.sized_shares == 0
    assert cand_shallow is None
    assert guard.peak_reverse_armed is False
    assert guard.reverse_flatten is False
    assert guard.reverse_candidate is None

    # 2. Fail-closed safety checks (unprotected shares, drawdown breaker, rate budget).
    unsafe_dec = conv.evaluate_extreme_volume_reconcile_reverse(
        shallow_req.model_copy(update={"unprotected_shares_count": 1})
    )
    assert unsafe_dec.should_reverse is False
    assert unsafe_dec.blocked_reason == "UNPROTECTED_SHARES_PRESENT"

    # 3. True extreme-volume climax break (bvr >= 5.0, wick >= 0.35, >= 2R) triggers flatten_first.
    climax_req = conv.ExtremeVolumeReconcileInput(
        symbol="NVDA",
        position_side="LONG",
        session="RTH",
        current_price=Decimal("144.00"),
        vwap_price=Decimal("139.00"),
        reconcile_level_px=Decimal("144.50"),
        natr_pct=Decimal("0.015"),
        favorable_r_multiple=Decimal("2.80"),
        vwap_extension_natr=Decimal("2.40"),
        climax_bar_vol_ratio=Decimal("5.50"),
        tod_rvol=Decimal("4.20"),
        climax_vol_zscore=Decimal("3.80"),
        rejection_wick_ratio=Decimal("0.45"),
        failed_continuation=True,
        at_session_extreme=True,
        n_reconcile_events=25,
        reconcile_reversal_hit_rate=Decimal("0.68"),
        etb_available=True,
    )
    ok_climax, dec_climax, cand_climax = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        climax_req, now_utc=sim.now
    )
    assert ok_climax is True
    assert dec_climax.should_reverse is True
    assert dec_climax.flatten_first is True
    assert dec_climax.high_conviction_climax is True
    assert dec_climax.route_type == "DIRECT_SHORT_ETB"
    assert dec_climax.execution_side == "SHORT"
    assert dec_climax.reverse_trailing_policy == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert dec_climax.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT
    assert dec_climax.unprotected_shares_count == 0
    assert guard.peak_reverse_armed is True
    assert guard.reverse_flatten is True
    assert cand_climax is not None
    assert cand_climax["reconcile_reverse_decision"]["flatten_first"] is True
    assert cand_climax["reconcile_reverse_decision"]["reverse_route"] == "DIRECT_SHORT_ETB"

    # Non-ETB / OVERNIGHT routes cleanly to verified inverse hedge NVDS.
    inv_dec = conv.evaluate_extreme_volume_reconcile_reverse(
        climax_req.model_copy(update={"etb_available": False, "session": "OVERNIGHT"})
    )
    assert inv_dec.should_reverse is True
    assert inv_dec.route_type == "INVERSE_HEDGE_ETF"
    assert inv_dec.resolved_symbol == "NVDS"
    assert inv_dec.execution_side == "LONG"
    assert inv_dec.is_inverse_hedge is True


def test_nvda_premarket_to_rth_pyramid_and_climax_reconcile_reverse_e2e_alpaca_sim(
    tmp_path: pathlib.Path,
) -> None:
    """E2E AlpacaSim: NVDA PM extreme-volume entry -> RTH pyramid -> climax reconcile reverse."""
    pm_utc = datetime(2026, 11, 30, 13, 30, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    sim = FaultInjectingAlpacaSim(
        start=pm_utc,
        session="PRE_MARKET",
        wash_trade_protection=True,
        wash_trade_model="documented",
        replace_pending="until_time_passes",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "NVDA",
        marginable=True,
        shortable=True,
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim.set_price("NVDA", "130.00")

    sim_pa2 = FaultInjectingAlpacaSim(start=pm_utc, session="PRE_MARKET")
    sim_pa3 = FaultInjectingAlpacaSim(start=pm_utc, session="PRE_MARKET")
    for s in (sim_pa2, sim_pa3):
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset(
            "NVDA",
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        s.set_price("NVDA", "130.00")

    manifest_dir = tmp_path / "manifests"
    _write_clean_tca_manifest(manifest_dir)
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": sim_pa2,
            "ALPACA_PA3": sim_pa3,
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    runner.refresh_accounts(farm, sim.now, "PRE_MARKET", publish=False)

    # 1. Causal MTF playback -> SymbolOpportunityConfidence -> PM collared entry plan.
    pb = disc.evaluate_symbol_mtf_volume_playback(
        _build_synthetic_prewall_1m_bars("NVDA"), symbol="NVDA"
    )
    nvda_policy = conv.extract_asset_margin_policy(sim.get_asset("NVDA"), side="LONG")
    pm_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="NVDA",
            side="LONG",
            session="PRE_MARKET",
            spread_bps=Decimal("8.0"),
            dollar_vol_usd=Decimal("50000000"),
            natr_pct=Decimal("0.015"),
            mtf_alignment_score=Decimal("92.0"),
            intervals_available_count=pb["intervals_available_count"],
            tod_rvol=Decimal("3.2"),
            bar_vol_ratio=Decimal("4.2"),
            vol_zscore=Decimal("3.5"),
            move_from_open_pct=Decimal("2.8"),
            n_ignition_events=145,
            n_reconcile_events=max(10, pb["n_reconcile_events"]),
            ignition_1r_hit_rate=Decimal("0.64"),
            ignition_stop_survival_rate=Decimal("0.88"),
            reconcile_reversal_hit_rate=Decimal("0.68"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("90.0"),
        )
    )
    pm_plan = pf.resolve_lane_entry_plan(
        {"ALPACA_PA1": lane},
        symbol="NVDA",
        side="LONG",
        session="PRE_MARKET",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            "NVDA": {
                "last_price": Decimal("130.00"),
                "natr_pct": Decimal("0.015"),
                "spread_bps": Decimal("8.0"),
                "asset_margin_policy": nvda_policy,
            }
        },
        signal=_make_nvda_signal(session="PRE_MARKET", entry_price=Decimal("130.00")),
        opportunity=pm_opp,
        symbol_lock=farm.symbol_lock,
        now_s=sim.now.timestamp(),
    )
    assert pm_plan is not None
    assert pm_plan.opportunity_leverage is not None
    assert pm_plan.opportunity_leverage.arm_rth_pyramid_on_open is True
    assert pm_plan.opportunity_leverage.protection_order_type == "STOP_LIMIT"
    assert pm_plan.opportunity_leverage.unprotected_shares_count == 0

    entry_res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("130.00"),
        natr_pct=Decimal("0.015"),
        session="PRE_MARKET",
        origin="FIRST_HINT",
        entry_plan=pm_plan,
        asset_margin_policy=nvda_policy,
        now_s=sim.now.timestamp(),
    )
    assert entry_res is not None
    initial_qty = int(entry_res["qty"])
    assert initial_qty >= 1
    assert entry_res["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert int(Decimal(str(sim.get_open_position("NVDA").qty))) == initial_qty

    # 2. Transition into RTH (11:00 ET), restore PM guard, attach native stop & pyramid.
    rth_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    for s in (sim, sim_pa2, sim_pa3):
        s.set_time(rth_utc)
    assert sim.market_session == "RTH"
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = execution.restore_guards(
        farm,
        positions={
            "ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
    )
    guard = guards["NVDA"]
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard.fetch()
    assert guard.child is not None

    sim.set_price("NVDA", "134.50")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("134.50"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()
    assert guard.lock_tier >= 1

    guard.last_pyramid_mono = 0.0
    guard.last_stop_replace_mono = 0.0
    guard.target_vol_annual = Decimal("0.30")
    # Only the positive control models a venue allowing an IOC beside a working stop.
    sim.wash_trade_protection = False
    sim.replace_pending = "never"
    pyr = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("134.50"),
        spread_bps=Decimal("3.0"),
        macro_regime=1,
        conviction_score=Decimal("90"),
        realized_vol_annual=Decimal("0.22"),
        stress_vix_level=Decimal("16.0"),
    )
    sim.wash_trade_protection = True
    sim.replace_pending = "until_time_passes"
    assert pyr["ok"] is True, f"Expected pyramid ok, got {pyr}"
    assert pyr["total_qty_after"] > initial_qty
    cov_pyr = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_pyr["unprotected_shares_count"] == 0
    assert cov_pyr["natively_protected_shares"] == pyr["total_qty_after"]

    # 3. Climax volume spike -> reconcile break triggers flatten_first & opposite-leg SHORT Guard.
    sim.set_price("NVDA", "140.00")
    guard.last_stop_replace_mono = 0.0
    execution.drive_guard_price(guard, Decimal("140.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    sim.complete_replace()
    guard.fetch()

    climax_px = guard.stop + Decimal("0.05")
    climax_req = conv.ExtremeVolumeReconcileInput(
        symbol="NVDA",
        position_side="LONG",
        session="RTH",
        current_price=climax_px,
        vwap_price=Decimal("133.00"),
        reconcile_level_px=climax_px + Decimal("0.05"),
        natr_pct=Decimal("0.015"),
        favorable_r_multiple=Decimal("3.10"),
        vwap_extension_natr=Decimal("2.50"),
        climax_bar_vol_ratio=Decimal("5.60"),
        tod_rvol=Decimal("4.40"),
        climax_vol_zscore=Decimal("3.90"),
        rejection_wick_ratio=Decimal("0.46"),
        failed_continuation=True,
        at_session_extreme=True,
        n_reconcile_events=25,
        reconcile_reversal_hit_rate=Decimal("0.68"),
        etb_available=True,
    )
    triggered, dec_rev, _cand = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        climax_req, now_utc=sim.now
    )
    assert triggered is True
    assert dec_rev.should_reverse is True
    assert guard.reverse_flatten is True
    assert guard.reconcile_reverse_decision is not None
    assert guard.child is not None

    # Drive flatten-first exit tick so LONG is confirmed flat on broker before admitting SHORT.
    child_id = guard.child.id
    sim.set_price("NVDA", str(climax_px))
    for _ in range(3):
        if sim.inspect_position("NVDA") is None:
            break
        guard.last_exit_check = 0.0
        guard.last_exit_submit_mono = 0.0
        execution.drive_guard_price(guard, climax_px, "RTH", trade_ts=sim.now, now_utc=sim.now)
    guard.fetch()
    guard.child = sim.get_order_by_id(child_id)
    assert guard.child.status.value in {"filled", "canceled"}
    assert sim.inspect_position("NVDA") is None

    # Sync ledger closed_at via restore_guards (as run_execution does when flat) & enqueue.
    execution.restore_guards(
        farm,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        existing_guards={"NVDA": guard},
    )
    pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec_flat = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=sim.now,
    )
    assert rec_flat["closed_symbols"] == ["NVDA"]
    assert rec_flat["enqueued_reverses"] == ["NVDA"]
    assert pending_reverses["NVDA"].reverse_side == "SHORT"
    assert pending_reverses["NVDA"].reconcile_reverse_decision is not None
    assert pending_reverses["NVDA"].reconcile_reverse_decision["flatten_first"] is True

    # Advance past rapid-reentry cooldown and admit opposite SHORT Guard with native stop.
    for s in (sim, sim_pa2, sim_pa3):
        s.advance(61)
        s.set_price("NVDA", "137.00")
    rev_guards: dict[str, execution.Guard] = {}
    ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=_FakeDataClient({"NVDA": (136.98, 137.02)}, sim.now),
        trade=SimpleNamespace(symbol="NVDA", price=137.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=rev_guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns=cooldowns,
        now_utc=sim.now,
    )
    assert ok_rev is True, f"Expected AUTO_REVERSE_DISPATCHED, got {reason_rev}"
    assert reason_rev == "AUTO_REVERSE_DISPATCHED"
    assert "NVDA" in rev_guards
    short_guard = rev_guards["NVDA"]
    assert short_guard.side == "SHORT"
    assert short_guard.reconcile_reverse_decision is not None
    assert (
        short_guard.reconcile_reverse_decision["reverse_trailing_policy"]
        == "4_TIER_LOSSLESS_PROGRESSIVE"
    )
    rev_acct = short_guard.lane.account
    rev_positions = {
        acct: (
            {"NVDA": farm.lanes[acct].trading_client.get_open_position("NVDA")}
            if acct == rev_acct
            else {}
        )
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    cov_rev = execution.build_lossless_coverage_record(
        farm,
        rev_guards,
        rev_positions,
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={DataFeed.SIP: sim.now},
    )
    assert cov_rev["unprotected_shares_count"] == 0


def test_wave3_reto_rocket_5of5_routes_l1_tier3_cap_and_high_liq_mid_large_scales_l2(
    tmp_path: pathlib.Path,
) -> None:
    """Wave-3A routing: RETO-archetype 5/5 rocket -> L1_ORB_BURST (0.60s, TIER_3 cap & qty=1 live);
    TIER_1 high-liq mid-large 5/5 mega-trend -> L2_STRUCTURAL_TREND (0.75s, scaled cash & auto-lev).
    """
    sim_time = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)  # 10:00 ET (RTH)
    sims = {
        acct: FaultInjectingAlpacaSim(start=sim_time, session="RTH")
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    for s in sims.values():
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        for sym, px in (("RETO", "14.50"), ("META", "540.00")):
            s.set_asset(
                sym,
                marginable=True,
                shortable=True,
                easy_to_borrow=True,
                fractionable=False,
                margin_requirement_long="50",
                margin_requirement_short="50",
            )
            s.set_price(sym, px)

    manifest_dir = tmp_path / "manifests"
    _write_clean_tca_manifest(manifest_dir)
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(paper_dir, alpaca_clients=sims)
    runner.refresh_accounts(farm, sim_time, "RTH", publish=False)

    scanner_doc = {
        "generated_at_utc": sim_time.isoformat(),
        "macro_regime": {
            "regime": 1,
            "stress_vix_level": "15.5",
            "vix_available": True,
            "crash_detected": False,
        },
        "entries": [
            {
                "symbol": "RETO",
                "side": "BUY",
                "last_price": Decimal("14.50"),
                "natr_pct": Decimal("0.018"),
                "spread_bps": Decimal("6.0"),
                "dollar_volume": Decimal("45000000"),  # huge intraday explosion
                "prior_adv20_shares": Decimal("42000"),  # thin prior ADV20 -> TIER_3 cap
                "thin_prior_adv20": True,
                "rvol_normalized": Decimal("4.8"),
                "research_conviction_score": Decimal("79"),
                "mtf_alignment_score": Decimal("95"),
                "move_from_open_pct": Decimal("18"),
                "vol_buildup_ratio": Decimal("3.2"),
                "first_hint_uv_ignition": True,
                "extreme_mover_eligible": True,
                "positive_prewall_edge": True,
                "macro_regime": 1,
                "intervals": {iv: "UP" for iv in ("1m", "5m", "15m", "1h", "1D")},
                "playback_scarcity": {
                    "playback_events_n": 18,
                    "n_ignition_events": 6,
                    "reconcile_events_n": 12,
                    "mtf_intervals_available": 5,
                    "shrunk_hit_1r_rate": "0.60",
                    "shrunk_rule612_survival_rate": "0.84",
                    "shrunk_reconcile_hit_rate": "0.62",
                },
                "volume_breakpoint": {
                    "tod_rvol": "4.8",
                    "bar_vol_ratio": "4.1",
                    "vol_buildup_ratio": "3.2",
                    "vol_zscore": "3.6",
                },
            },
            {
                "symbol": "META",
                "side": "BUY",
                "last_price": Decimal("540.00"),
                "natr_pct": Decimal("0.014"),
                "spread_bps": Decimal("3.5"),
                "dollar_volume": Decimal("280000000"),
                "prior_adv20_shares": Decimal("14000000"),
                "thin_prior_adv20": False,
                "rvol_normalized": Decimal("4.2"),
                "vol_buildup_ratio": Decimal("2.8"),
                "realized_vol_annual": Decimal("0.14"),
                "target_vol_annual": Decimal("0.25"),
                "research_conviction_score": Decimal("92.0"),
                "mtf_alignment_score": Decimal("95"),
                "move_from_open_pct": Decimal("4.3"),
                "first_hint_uv_ignition": True,
                "extreme_mover_eligible": True,
                "positive_prewall_edge": True,
                "macro_regime": 1,
                "intervals": {iv: "UP" for iv in ("1m", "5m", "15m", "1h", "1D")},
                "playback_scarcity": {
                    "playback_events_n": 120,
                    "n_ignition_events": 84,
                    "reconcile_events_n": 36,
                    "mtf_intervals_available": 5,
                    "shrunk_hit_1r_rate": "0.70",
                    "shrunk_rule612_survival_rate": "0.90",
                    "shrunk_reconcile_hit_rate": "0.70",
                },
                "volume_breakpoint": {
                    "tod_rvol": "4.2",
                    "bar_vol_ratio": "4.5",
                    "vol_buildup_ratio": "2.8",
                    "vol_zscore": "3.8",
                },
            },
        ],
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "top_candidates": [
                {
                    "symbol": "RETO",
                    "early_momentum_rocket": True,
                    "list_memberships": ["mega_trend_mtf_unanimous", "landscape_extreme_movers"],
                    "mtf_mega_trend": {
                        "aligned": True,
                        "aligned_intervals_count": 5,
                        "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
                        "direction": "LONG",
                    },
                    "lossless_1000rpm_plan": {
                        "venue_profile": "ALPACA_PAPER_1000",
                        "max_rpm": 1000,
                        "exit_reserve_rpm": 100,
                        "ratchet_cadence_secs": 0.60,
                        "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
                        "size_cap_policy": "TIER_3_CAP_AND_LIVE_QTY_1",
                        "unprotected_shares_count": 0,
                    },
                },
                {
                    "symbol": "META",
                    "early_momentum_rocket": False,
                    "list_memberships": [
                        "mega_trend_mtf_unanimous",
                        "lossless_high_liq_mid_large_caps",
                    ],
                    "mtf_mega_trend": {
                        "aligned": True,
                        "aligned_intervals_count": 5,
                        "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
                        "direction": "LONG",
                    },
                    "lossless_1000rpm_plan": {
                        "venue_profile": "ALPACA_PAPER_1000",
                        "max_rpm": 1000,
                        "exit_reserve_rpm": 100,
                        "ratchet_cadence_secs": 0.75,
                        "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
                        "size_cap_policy": "SCALED_CASH_AND_SCARCITY_AUTO_LEVERAGE",
                        "unprotected_shares_count": 0,
                    },
                },
            ],
        },
    }

    rows = pf._paper_scanner_rows(scanner_doc, calibration={})
    qual_reto = pf.classify_symbol_liquidity_quality(rows["RETO"])
    assert qual_reto["symbol_quality_tier"] == pf._QUALITY_TIER_3
    assert qual_reto["live_qty_cap_one"] is True
    assert "THIN_PRIOR_ADV20" in qual_reto["reasons"]

    # 1. RETO-archetype landscape rocket -> L1_ORB_BURST (0.60s, TIER_3 cap, zero unprotected)
    reto_plan = farm.route_situations(
        rows["RETO"],
        rows,
        macro_regime=1,
        session="RTH",
        now_s=sim_time.timestamp(),
    )
    assert isinstance(reto_plan, pf.PaperLaneEntryPlan)
    assert reto_plan.account == "ALPACA_PA1"
    assert reto_plan.lane_id == "L1_ORB_BURST"
    assert reto_plan.symbol_quality_tier == pf._QUALITY_TIER_3
    assert reto_plan.paper_only is True
    assert reto_plan.live_execution_enabled is False
    assert reto_plan.auto_leverage_plan is not None
    assert reto_plan.auto_leverage_plan["size_cap_policy"] == "TIER_3_CAP_AND_LIVE_QTY_1"
    assert reto_plan.auto_leverage_plan["live_qty_cap"] == 1
    assert reto_plan.lossless_protection is not None
    assert reto_plan.lossless_protection["max_rpm"] == 1000
    assert reto_plan.lossless_protection["exit_reserve_rpm"] >= 100
    assert reto_plan.lossless_protection["ratchet_cadence_secs"] == 0.60
    assert reto_plan.lossless_protection["unprotected_shares_count"] == 0
    assert Decimal(reto_plan.qty) * reto_plan.limit_price <= Decimal("100000") * Decimal(
        "0.10"
    ) + Decimal("1")

    reto_res = farm.lanes["ALPACA_PA1"].submit_guarded_entry(
        symbol="RETO",
        side="LONG",
        ref_price=reto_plan.ref_price,
        natr_pct=reto_plan.natr_pct,
        session="RTH",
        origin=reto_plan.origin,
        entry_plan=reto_plan,
        now_s=sim_time.timestamp(),
    )
    assert reto_res is not None
    assert int(reto_res["qty"]) == reto_plan.qty

    # 2. TIER_1 high-liq mid-large 5/5 mega-trend -> L2_STRUCTURAL_TREND (0.75s, scaled cash/lev)
    meta_plan = farm.route_situations(
        rows["META"],
        rows,
        macro_regime=1,
        session="RTH",
        now_s=sim_time.timestamp(),
    )
    assert isinstance(meta_plan, pf.PaperLaneEntryPlan)
    assert meta_plan.account == "ALPACA_PA2"
    assert meta_plan.lane_id == "L2_STRUCTURAL_TREND"
    assert meta_plan.symbol_quality_tier == pf._QUALITY_TIER_1
    assert meta_plan.recommended_cash_alloc_pct is not None
    assert meta_plan.recommended_cash_alloc_pct >= Decimal("0.65")
    assert meta_plan.opportunity_leverage is not None
    assert meta_plan.opportunity_leverage.leverage_factor >= Decimal("1.0")
    assert meta_plan.auto_leverage_plan is not None
    assert (
        meta_plan.auto_leverage_plan["size_cap_policy"] == "SCALED_CASH_AND_SCARCITY_AUTO_LEVERAGE"
    )
    assert meta_plan.lossless_protection is not None
    assert meta_plan.lossless_protection["max_rpm"] == 1000
    assert meta_plan.lossless_protection["exit_reserve_rpm"] >= 100
    assert meta_plan.lossless_protection["ratchet_cadence_secs"] == 0.75
    assert meta_plan.lossless_protection["unprotected_shares_count"] == 0

    meta_res = farm.lanes["ALPACA_PA2"].submit_guarded_entry(
        symbol="META",
        side="LONG",
        ref_price=meta_plan.ref_price,
        natr_pct=meta_plan.natr_pct,
        session="RTH",
        origin=meta_plan.origin,
        entry_plan=meta_plan,
        now_s=sim_time.timestamp(),
    )
    assert meta_res is not None
    assert Decimal(meta_res["qty"]) * meta_plan.limit_price > Decimal("100000") * Decimal("0.10")

    guards = execution.restore_guards(
        farm,
        positions={
            "ALPACA_PA1": {"RETO": sims["ALPACA_PA1"].get_open_position("RETO")},
            "ALPACA_PA2": {"META": sims["ALPACA_PA2"].get_open_position("META")},
            "ALPACA_PA3": {},
        },
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim_time)
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        {
            "ALPACA_PA1": {"RETO": sims["ALPACA_PA1"].get_open_position("RETO")},
            "ALPACA_PA2": {"META": sims["ALPACA_PA2"].get_open_position("META")},
            "ALPACA_PA3": {},
        },
        session="RTH",
        now_utc=sim_time,
        last_feed_trade={DataFeed.SIP: sim_time},
    )
    assert cov["unprotected_shares_count"] == 0
