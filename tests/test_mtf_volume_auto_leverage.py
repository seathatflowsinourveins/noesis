"""Tests for ADR-0040 / ADR-0044 MTF playback confidence, auto-leverage & climax reverse."""

from __future__ import annotations

import hashlib
import json
import pathlib
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import AccountStatus, AssetExchange, OrderSide, TimeInForce
from alpaca.trading.models import Asset, TradeAccount
from alpaca.trading.requests import StopOrderRequest
from pydantic import ValidationError
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim, session_at

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import risk as rk
from tier0_sota.live import execution, runner, scanner
from tier0_sota.live import paper_farm as pf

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


_PRICE = Decimal(100)
_ETB = {"easy_to_borrow": True, "shortable": True, "borrow_source": "alpaca_paper_asset"}
_NO_SHORT = "SHORT_NOT_ETB_AND_NO_VERIFIED_INVERSE_HEDGE"
_NIGHT = "OVERNIGHT_SHORT_REQUIRES_VERIFIED_INVERSE_HEDGE"
_RESERVE = "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
_ZERO = "SIZED_SHARES_ZERO"


def _climax_sessions():
    for clock in ("21:00", "09:14", "10:05", "17:00"):
        local = datetime.fromisoformat(f"2026-09-21T{clock}")
        yield local.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)


def _farm(
    root: pathlib.Path, now: datetime, live: bool, symbol: str = "ZCLMX", qty: str = "3"
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim]:
    root.mkdir(parents=True)
    sim = FaultInjectingAlpacaSim(start=now, auto_fill=False, paper=not live)
    sim.set_asset(symbol, fractionable=True)
    sim.set_price(symbol, _PRICE)
    if Decimal(qty):
        sim.open_position(symbol, qty, _PRICE)
    farm: pf.PaperFarmCoordinator
    if live:
        farm = pf.AlpacaLiveVenueCoordinator(root, trading_client=sim)
    else:
        clients = {key: FaultInjectingAlpacaSim(start=now) for key in pf.ALPACA_LANE_PROFILES}
        clients[next(iter(clients))] = sim
        farm = pf.PaperFarmCoordinator(root, alpaca_clients=clients)
    runner.refresh_accounts(farm, now, session_at(now), publish=False)
    return farm, sim


def _adopt(farm: pf.PaperFarmCoordinator, now: datetime) -> execution.Guard:
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, {}, session=session_at(now), now_utc=now, attach_stops=False
    )
    return guard


def _sync_live_scan(guard: execution.Guard, doc: dict[str, Any]) -> None:
    path = guard.lane.duckdb_path.parent / "live_whole_market_movers_manifest.json"
    path.write_text(json.dumps(doc))
    rows = pf._paper_scanner_rows(doc, {})
    signature = execution._scan_signature(path)
    assert signature is not None
    execution._sync_guard_pyramid_metadata(
        guard,
        scan_generation=doc["generated_at_utc"],
        row_meta=rows.get(guard.symbol),
        scan_source=(path, signature),
    )


def _scan(
    guard: execution.Guard,
    now: datetime,
    borrow: dict[str, Any],
    *,
    z: float = 3,
    broken: bool = True,
) -> conv.ExtremeVolumeReconcileInput:
    row = {
        "symbol": guard.symbol,
        "side": guard.side,
        "last_price": 100,
        "reversal_convergence": {
            "reconcile_level_px": 100 if broken else 99,
            "wick_rejection_ratio": 0.6,
            "vwap_dist_natr": 3,
            "auto_reverse_ready": True,
        },
        "volume_breakpoint": {"bar_vol_ratio": 3.5, "vol_zscore": z, "tod_rvol": 0},
        "playback_scarcity": {"reconcile_events_n": 50, "shrunk_reconcile_hit_rate": 0.8},
        **borrow,
    }
    doc = {"generated_at_utc": now.isoformat(), "entries": [row], "macro_regime": {"regime": 0}}
    if guard.lane.environment == "LIVE":
        _sync_live_scan(guard, doc)
        with ExitStack() as clock:
            tiers._anchor_execution_clock(clock, now)
            req = guard._build_extreme_volume_reconcile_input(_PRICE, session_at(now))
        assert req is not None
        return req
    rows = pf._paper_scanner_rows(doc, {})
    execution._sync_guard_pyramid_metadata(
        guard, scan_generation=now.isoformat(), row_meta=rows[guard.symbol]
    )
    req = guard._build_extreme_volume_reconcile_input(_PRICE, session_at(now), now_utc=now)
    assert req is not None
    return req


def _trade(guard: execution.Guard, now: datetime, price: Decimal = _PRICE) -> None:
    with ExitStack() as clock:
        if guard.lane.environment == "LIVE":
            tiers._anchor_execution_clock(clock, now)
        assert execution.drive_guard_price(guard, price, session_at(now), trade_ts=now, now_utc=now)
    if guard.protection_fault_code:
        assert guard.triggered and guard.protection_fault_code == "DEFERRED_STOP_FILLED_UNCOVERED"


def _state(guard: execution.Guard) -> tuple[dict[str, Any], str | None]:
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        row = db.execute(
            "SELECT reconcile_reverse_state, reverse_queue_state FROM paper_entry_decisions "
            "WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone()
    assert row
    return json.loads(row[0] or "{}"), row[1]


def _no_live_signal(
    guard: execution.Guard, sim: FaultInjectingAlpacaSim, now: datetime, price: Decimal = _PRICE
) -> None:
    with ExitStack() as clock:
        tiers._anchor_execution_clock(clock, now)
        assert guard._build_extreme_volume_reconcile_input(price, session_at(now)) is None
    assert guard.reconcile_context is guard.reconcile_scan is None
    assert not sim.calls("cancel_order_by_id")
    assert _state(guard)[1] is None


def _plain(guard: execution.Guard) -> None:
    state, intent = _state(guard)
    assert guard.triggered and guard.reverse_flatten
    assert guard.is_climax_close_only and state["paper_close_cause"] == "CLIMAX_CLOSE_ONLY"
    assert guard.reverse_candidate is state["reverse_candidate"] is intent is None
    assert guard.reconcile_reverse_decision is state["reconcile_reverse_decision"] is None
    assert guard.peak_reverse_armed is state["peak_reverse_armed"] is False


def _restart(
    farm: pf.PaperFarmCoordinator, guard: execution.Guard, now: datetime
) -> execution.Guard:
    positions = runner.refresh_accounts(farm, now, session_at(now), publish=False)
    restored = execution.restore_guards(farm, positions, now_utc=now)[guard.symbol]
    assert restored is not guard and restored.client_id == guard.client_id
    if restored.lane.environment == "LIVE":
        pending: dict[str, execution.PendingReverseCandidate] = {}
        execution._restore_reverse_queue(farm, pending, now_utc=now)
        assert not pending and not restored.reverse_armed_here
        assert restored.reconcile_context is restored.reconcile_scan is None
        assert _state(restored)[1] is None
    return restored


def _pending(
    farm: pf.PaperFarmCoordinator,
    guard: execution.Guard,
    now: datetime,
    *,
    expect_flat: bool = False,
) -> dict[str, execution.PendingReverseCandidate]:
    positions = runner.refresh_accounts(farm, now, session_at(now), publish=False)
    previous = {guard.symbol: guard}
    active = execution.restore_guards(farm, positions, existing_guards=previous, now_utc=now)
    pending: dict[str, execution.PendingReverseCandidate] = {}
    result = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards=previous,
        active_guards=active,
        positions=positions,
        pending_reverses=pending,
        reentry_cooldowns={},
        session=session_at(now),
        now_utc=now,
    )
    if expect_flat:
        assert result["closed_symbols"] == [guard.symbol]
        assert not result["enqueued_reverses"]
    execution._restore_reverse_queue(farm, pending, now_utc=now)
    return pending


def _check_scan_trade(tmp_path: pathlib.Path, now: datetime, live: bool, case: str) -> None:
    session = session_at(now)
    symbol = "NVDA" if case == "inverse" else "ZCLMX"
    short = case in {"short", "zero", "reserve"}
    farm, sim = _farm(tmp_path, now, live, symbol, "-3" if short else "3")
    guard = _adopt(farm, now)
    if case == "zero":
        guard.lane.start_equity = Decimal(1)
    if case == "reserve":
        # Every slot belongs to exits. Even the first entry request must be refused.
        guard.lane.rate_budget = rk.ProtectiveExitRateBudget(100, Decimal(1))
    borrow = _ETB if case == "verified" else {**_ETB, "easy_to_borrow": False}
    req = _scan(
        guard,
        now,
        {} if case == "unknown" else borrow,
        z=2.9 if case == "low_z" else 3,
        broken=case != "level",
    )
    decision = conv.evaluate_extreme_volume_reconcile_reverse(
        req,
        rate_budget=rk.ProtectiveExitRateBudget(100, Decimal(1)) if case == "reserve" else None,
    )
    before = _state(guard)
    _trade(guard, now)
    assert req.etb_available is (case == "verified" and not live)
    route = {"inverse": "INVERSE_HEDGE_ETF", "short": "DIRECT_LONG"}.get(case)
    if case == "verified" and not live and session != "OVERNIGHT":
        route = "DIRECT_SHORT_ETB"
    reason = {
        "low_z": "CLIMAX_VOLUME_SHOCK_NOT_MET",
        "level": "RECONCILE_LEVEL_NOT_BROKEN",
        "zero": _ZERO,
        "reserve": _RESERVE,
    }.get(case, _NIGHT if session == "OVERNIGHT" else _NO_SHORT)
    assert decision.blocked_reason == (None if route else reason)
    if case in {"low_z", "level"} or (live and not route):
        assert not guard.triggered and not guard.reverse_flatten
        assert not sim.calls("submit_order")
        assert _state(guard) == before
        return
    assert guard.triggered
    if route:
        state, intent = _state(guard)
        assert intent and json.loads(intent)["reverse_symbol"] == decision.resolved_symbol
        assert state["reconcile_reverse_decision"]["reverse_route"] == route
        assert guard.peak_reverse_armed and guard.reverse_candidate
        assert "paper_close_cause" not in state
    else:
        _plain(guard)
        assert not guard.lane.counters["reverses"]
        if case == "reserve":
            assert guard.lane.rate_budget._timestamps
        # A later peak must never rearm the ordinary peak-reversal path.
        guard.peak_favorable_px = Decimal(70 if short else 130)
    for _ in range(3):
        _trade(guard, now)
    if not route:
        _plain(guard)
    assert len(sim.calls("submit_order")) == 1
    (order,) = sim.inspect_orders()
    assert Decimal(str(order.qty)) == 3
    assert order.side and order.side.value == ("buy" if short else "sell")
    assert order.type and order.type.value == ("market" if session == "RTH" else "limit")
    sim.fill(order.id)
    assert sim.inspect_position(symbol) is None
    pending = _pending(farm, guard, now)
    if route:
        assert pending[decision.resolved_symbol].reverse_symbol == decision.resolved_symbol
        assert pending[decision.resolved_symbol].reverse_side == decision.execution_side
    else:
        assert pending == {}
    counts = {k: v for k, v in guard.lane.counters.items() if k.startswith("climax_close_")}
    tag = "with_reverse" if route else "only"
    assert counts == ({} if live else {f"climax_close_{tag}_{session}": 1})


def _check_borrow_evidence_expires(tmp_path: pathlib.Path, now: datetime, live: bool) -> None:
    farm, sim = _farm(tmp_path, now, live)
    guard = _adopt(farm, now)
    for change in [
        {"shortable": 1},
        {"easy_to_borrow": "true"},
        {"borrow_status": "HTB"},
        {"borrow_source": "ibkr_paper_4002"},
        {"borrow_source": None},
    ]:
        req = _scan(guard, now, {**_ETB, **change, "etb_available": True})
        assert req.etb_available is live
    _scan(guard, now, {**_ETB, "etb_available": False}, broken=False)
    assert guard.reconcile_context
    if live:
        for row in ({}, _ETB, None):
            _scan(guard, now, {**_ETB, "etb_available": True}, broken=False)
            _sync_live_scan(
                guard,
                {
                    "generated_at_utc": now.isoformat(),
                    "entries": [] if row is None else [{"symbol": guard.symbol, **row}],
                    "macro_regime": {"regime": 0},
                },
            )
            _trade(guard, now)
            _no_live_signal(guard, sim, now)
            assert not guard.triggered and not sim.calls("submit_order")
        return
    evidence = dict(guard.reconcile_context)
    for row in ({}, _ETB):
        execution._sync_guard_pyramid_metadata(guard, scan_generation="next", row_meta=row)
        assert guard.reconcile_context == {**evidence, "etb_available": bool(row) and not live}
    execution._sync_guard_pyramid_metadata(guard, scan_generation="next", row_meta=None)
    assert guard.reconcile_context == {**evidence, "etb_available": False}
    _trade(guard, now)
    assert not guard.triggered and not sim.calls("submit_order")


def _check_borrow_recovery(
    root: pathlib.Path, now: datetime, live: bool, cold: bool, case: str
) -> None:
    first = now - timedelta(minutes=5)
    farm, sim = _farm(root, first, live)
    guard = _adopt(farm, first)
    _scan(guard, first, {} if case == "upgrade" else _ETB, broken=False)
    _trade(guard, first + timedelta(seconds=1))
    assert not guard.triggered
    row = {"symbol": guard.symbol, "side": guard.side, "last_price": 100}
    if case == "no_level_not_etb":
        row.update(_ETB, easy_to_borrow=False)
    elif case in {"current", "upgrade"}:
        row.update(_ETB)
    generation = (now - timedelta(minutes=1)).isoformat()
    doc = {
        "generated_at_utc": generation,
        "entries": [] if case == "row_gone" else [row],
        "macro_regime": {"regime": 0},
    }
    if live:
        _sync_live_scan(guard, doc)
    else:
        rows = pf._paper_scanner_rows(doc, {})
        execution._sync_guard_pyramid_metadata(
            guard, scan_generation=generation, row_meta=rows.get(guard.symbol)
        )
    verified = case in {"current", "upgrade"}
    saved = _state(guard)
    positions = runner.refresh_accounts(farm, now, session_at(now), publish=False)
    restored = execution.restore_guards(
        farm, positions, existing_guards=None if cold else {guard.symbol: guard}, now_utc=now
    )[guard.symbol]
    # A coverage pass or startup can be followed by a trade before any further scan sync.
    price = Decimal(99)
    if live:
        _no_live_signal(restored, sim, now, price)
        _trade(restored, now, price)
        _no_live_signal(restored, sim, now, price)
        assert not restored.triggered and not sim.calls("submit_order")
        assert _state(restored) == saved
        return
    req = restored._build_extreme_volume_reconcile_input(price, session_at(now), now_utc=now)
    _trade(restored, now, price)
    (order,) = sim.inspect_orders()
    sim.fill(order.id)
    assert sim.inspect_position(guard.symbol) is None
    pending = _pending(farm, restored, now)
    if verified and not cold:
        assert req and req.etb_available
        assert pending[guard.symbol].reverse_side == "SHORT"
    else:
        assert not pending
        _plain(restored)
        assert req and not req.etb_available
    assert saved[0]["reconcile_context"]["etb_available"] is verified


def _check_missing_scan_row(root: pathlib.Path, now: datetime, case: str, rebuild: bool) -> None:
    symbol = "NVDA" if case == "inverse" else "ZCLMX"
    short = case == "short"
    farm, sim = _farm(root, now, False, symbol, "-3" if short else "3")
    guard = _adopt(farm, now)
    assert _scan(guard, now, _ETB).etb_available
    _trade(guard, now, Decimal("99.99" if short else "100.01"))
    assert not guard.triggered and guard.reconcile_context
    evidence = dict(guard.reconcile_context)
    if rebuild:
        positions = runner.refresh_accounts(farm, now, session_at(now), publish=False)
        guard = execution.restore_guards(
            farm, positions, existing_guards={symbol: guard}, now_utc=now
        )[symbol]
    execution._sync_guard_pyramid_metadata(
        guard, scan_generation=None if rebuild else "next", row_meta=None
    )
    req = guard._build_extreme_volume_reconcile_input(_PRICE, session_at(now), now_utc=now)
    _trade(guard, now)
    assert guard.reconcile_context == {**evidence, "etb_available": False}
    assert req and not req.etb_available
    (order,) = sim.inspect_orders()
    sim.fill(order.id)
    assert sim.inspect_position(symbol) is None
    pending = _pending(farm, guard, now)
    if case == "long":
        _plain(guard)
        assert not pending
    else:
        decision = conv.evaluate_extreme_volume_reconcile_reverse(req)
        assert decision.route_type == ("DIRECT_LONG" if short else "INVERSE_HEDGE_ETF")
        assert pending[decision.resolved_symbol].reverse_side == decision.execution_side


def _check_climax_age(
    root: pathlib.Path, now: datetime, live: bool, case: str, age: int | str
) -> None:
    symbol = "NVDA" if case == "inverse" else "ZCLMX"
    farm, sim = _farm(root, now, live, symbol, "-3" if case == "short" else "3")
    guard = _adopt(farm, now)
    seconds = age if isinstance(age, int) else (26 * 3600 if age == "return" else 60)
    stamp = now - timedelta(seconds=seconds)
    _scan(guard, stamp, {})
    assert guard.reconcile_context
    if live:
        assert "generated_at_utc" not in guard.reconcile_context
    if age == "legacy":
        guard.reconcile_context.pop("generated_at_utc", None)
    elif live and age == "invalid":
        assert guard.reconcile_scan
        doc = json.loads(guard.reconcile_scan[0].read_text())
        _sync_live_scan(guard, {**doc, "generated_at_utc": "bad"})
    elif age == "invalid":
        execution._sync_guard_pyramid_metadata(
            guard,
            scan_generation="bad",
            row_meta={"reconcile_level_px": 100, "failed_continuation": True},
        )
    elif age == "return":
        execution._sync_guard_pyramid_metadata(
            guard, scan_generation=(stamp + timedelta(minutes=1)).isoformat(), row_meta=None
        )
        if live:
            _no_live_signal(guard, sim, now)
        seconds = 59 * 60
        stamp = now - timedelta(seconds=seconds)
        _scan(guard, stamp, {})
    if age in ("legacy", 3600, 3601):
        if live or age == "legacy":
            guard.save()
        guard = _restart(farm, guard, now)
        positions = runner.refresh_accounts(farm, now, session_at(now), publish=False)
        guard = execution.restore_guards(
            farm, positions, existing_guards={symbol: guard}, now_utc=now
        )[symbol]
        execution._sync_guard_pyramid_metadata(guard, scan_generation=None, row_meta=None)
    if live:
        # LIVE uses the publication clock. Even the 59-minute replacement has expired.
        _no_live_signal(guard, sim, now)
    execution._sync_guard_pyramid_metadata(
        guard,
        scan_generation=now.isoformat(),
        row_meta={"symbol": symbol} if age in (3599, 3601) else None,
    )
    before = _state(guard)
    if live:
        _no_live_signal(guard, sim, now)
        request = _scan(guard, now, {}) if age == "return" else None
    else:
        request = guard._build_extreme_volume_reconcile_input(_PRICE, session_at(now), now_utc=now)
    # At 60:01 the print itself is only 59:59 after the scan. The loop clock decides.
    stamp_at_trade = now - timedelta(seconds=2) if age == 3601 else now
    with ExitStack() as clock:
        if live:
            tiers._anchor_execution_clock(clock, now)
        assert execution.drive_guard_price(
            guard, _PRICE, session_at(now), trade_ts=stamp_at_trade, now_utc=now
        )
    state, intent = _state(guard)
    fresh = age not in ("legacy", "invalid") and -5 <= seconds <= 3600
    assert (request is not None) is (age == "return" if live else fresh)
    expected = (age == "return" and case != "long") if live else fresh
    assert guard.triggered is expected
    if live:
        if age == "return":
            assert guard.reconcile_context and "generated_at_utc" not in guard.reconcile_context
        else:
            _no_live_signal(guard, sim, now)
        assert "climax_evidence_age_seconds" not in state
    else:
        assert guard.reconcile_context
        if age not in ("legacy", "invalid"):
            assert guard.reconcile_context["generated_at_utc"] == stamp.isoformat()
    if not expected:
        assert not guard.reverse_flatten and not sim.calls("submit_order")
        assert (state, intent) == before
        if age == 26 * 3600 and case == "long":
            _trade(guard, now, guard.stop)
            assert guard.triggered and len(sim.calls("submit_order")) == 1
            assert "climax_evidence_age_seconds" not in _state(guard)[0]
        return
    if case == "long":
        _plain(guard)
    else:
        assert intent and state["reconcile_reverse_decision"]["reverse_route"] == (
            "DIRECT_LONG" if case == "short" else "INVERSE_HEDGE_ETF"
        )
    (order,) = sim.inspect_orders()
    if not live:
        assert state["climax_evidence_age_seconds"] == seconds
    if age == "return":
        sim.advance(121)
        guard = _restart(farm, guard, sim.now)
        _trade(guard, sim.now)
        assert guard.triggered and [o.id for o in sim.inspect_orders()] == [order.id]
        sim.fill(order.id)
        assert sim.inspect_position(symbol) is None
        if live:
            _no_live_signal(guard, sim, sim.now)
        assert bool(_pending(farm, guard, sim.now)) is (case != "long" and not live)
        if not live:
            assert _state(guard)[0]["climax_evidence_age_seconds"] == seconds


def _age_cases(subtests: pytest.Subtests, root: pathlib.Path, *ages: int | str) -> None:
    for now in _climax_sessions():
        for live in (False, True):
            for case in ("long", "inverse", "short"):
                for age in ages:
                    with subtests.test(session=session_at(now), live=live, case=case, age=age):
                        path = root / session_at(now) / str(live) / case / str(age)
                        _check_climax_age(path, now, live, case, age)


def _check_confirmation_precedes_every_close_only_reason(
    tmp_path: pathlib.Path, now: datetime
) -> None:
    farm, sim = _farm(tmp_path, now, False)
    guard = _adopt(farm, now)
    base = _scan(guard, now, {})
    for block, settings in [
        (_NIGHT, {"session": "OVERNIGHT"}),
        (_NO_SHORT, {"session": "RTH"}),
        (_ZERO, {"session": "RTH", "etb_available": True, "equity_usd": Decimal(1)}),
        (_RESERVE, {"session": "RTH", "etb_available": True}),
    ]:
        req = base.model_copy(update=settings)
        budget = rk.ProtectiveExitRateBudget(100, Decimal(1)) if block == _RESERVE else None
        assert (
            conv.evaluate_extreme_volume_reconcile_reverse(req, rate_budget=budget).blocked_reason
            == block
        )
        for expected, change in [
            ("SESSION_CLOSED", {"session": "CLOSED"}),
            ("UNPROTECTED_SHARES_PRESENT", {"unprotected_shares_count": 1}),
            ("DAILY_DRAWDOWN_FUSE_TRIPPED", {}),
            ("EXTENSION_BELOW_CLIMAX_THRESHOLD", {"vwap_extension_natr": Decimal(0)}),
            ("CLIMAX_VOLUME_SHOCK_NOT_MET", {"climax_bar_vol_ratio": Decimal("3.4")}),
            ("CLIMAX_VOLUME_SHOCK_NOT_MET", {"climax_vol_zscore": Decimal("2.9")}),
            ("REJECTION_WICK_OR_FAILED_CONTINUATION_NOT_MET", {"rejection_wick_ratio": Decimal(0)}),
            ("RECONCILE_LEVEL_NOT_BROKEN", {"reconcile_level_px": Decimal(99)}),
            ("RECONCILE_CONFIDENCE_BELOW_THRESHOLD", {"reconcile_reversal_hit_rate": Decimal(0)}),
        ]:
            guard.lane._account_entries_gated = not change
            ok, decision, candidate = guard.maybe_trigger_extreme_volume_reconcile_reverse(
                req.model_copy(update=change),
                rate_budget=budget,
                drawdown_breaker=rk.DailyDrawdownBreaker(_PRICE, tripped=True)
                if not change
                else None,
            )
            assert decision.blocked_reason == expected
            assert not ok and candidate is None
    assert not guard.triggered and not sim.calls("submit_order")


def _check_restart_before_and_during_fill(
    tmp_path: pathlib.Path, now: datetime, live: bool, inverse: bool
) -> None:
    symbol = "NVDA" if inverse else "ZCLMX"
    farm, sim = _farm(tmp_path, now, live, symbol)
    guard = _adopt(farm, now)
    _scan(guard, now, {})
    guard.peak_reverse_armed = True
    before = _state(guard)
    _trade(guard, now)
    if live and not inverse:
        assert _state(guard) == before
        guard = _restart(farm, guard, now)
        _no_live_signal(guard, sim, now)
        _scan(guard, now, {})
        _trade(guard, now)
        assert _state(guard) == before
        assert not sim.calls("submit_order") and not guard.triggered
        return
    (order,) = sim.inspect_orders()
    if live:
        assert guard.reverse_armed_here and _state(guard)[1] is not None
    for partial in (False, True):
        if partial:
            sim.fill_partial(order.id, 1)
        guard = _restart(farm, guard, now)
        _trade(guard, now)
        if inverse:
            assert guard.reverse_candidate and guard.peak_reverse_armed
            if live:
                _no_live_signal(guard, sim, now)
            else:
                assert _state(guard)[1] is not None
        else:
            _plain(guard)
        assert [o.id for o in sim.inspect_orders()] == [order.id]
    sim.fill(order.id)
    assert sim.inspect_position(symbol) is None
    assert len(sim.calls("submit_order")) == 1
    assert bool(_pending(farm, guard, now)) is (inverse and not live)


def _check_stop_reservation(tmp_path: pathlib.Path, now: datetime, live: bool) -> None:
    farm, sim = _farm(tmp_path, now, live)
    stop = sim.submit_order(
        StopOrderRequest(
            symbol="ZCLMX", qty=3, side=OrderSide.SELL, time_in_force=TimeInForce.GTC, stop_price=95
        )
    )
    guard = _adopt(farm, now)
    _scan(guard, now, {})
    before = _state(guard)
    sim.reset_call_log()
    _trade(guard, now)
    if live:
        assert _state(guard) == before
        assert not sim.calls("submit_order") and not sim.calls("cancel_order_by_id")
        return
    _plain(guard)
    assert sim.inspect_order(stop.id).status.value == "canceled"
    (order,) = sim.inspect_orders()
    assert Decimal(str(order.qty)) == 3
    sim.fill(order.id)
    assert sim.inspect_position(guard.symbol) is None
    assert len(sim.calls("submit_order")) == 1
    assert not _pending(farm, guard, now)


def _check_plain_close_race(root: pathlib.Path, now: datetime, case: str) -> None:
    farm, sim = _farm(root, now, False)
    stop = None
    if case in {"partial", "full"}:
        stop = sim.submit_order(
            StopOrderRequest(
                symbol="ZCLMX",
                qty=3,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
                stop_price=95,
            )
        )
        sim.defer_cancels(stop.id)
    guard = _adopt(farm, now)
    _scan(guard, now, {})
    stale = replace(guard, peak_reverse_armed=True)
    sim.reset_call_log()
    _trade(guard, now)
    assert guard.trigger_cause == "CLIMAX_CLOSE_ONLY"
    _plain(guard)
    if stop:
        assert sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
        if case == "partial":
            sim.fill_partial(stop.id, 1)
    elif case == "gain":
        _trade(guard, now, Decimal(130))
        assert guard.fast_sell_armed
        _trade(guard, now, Decimal(120))
    else:
        _trade(guard, now, guard.stop - Decimal("0.01"))
    # Force a competing attribution even if the normal trigger checks suppressed it.
    guard.trigger_cause = "FAST_SELL_GAIN_PROTECT" if case == "gain" else "STOP_BREACH"
    guard.save()
    restored = _restart(farm, guard, now)
    _plain(restored)
    other = replace(stale, client_id="next")
    assert not execution._merge_guard_runtime_state(other, guard).is_climax_close_only
    merged = execution._merge_guard_runtime_state(stale, guard)
    assert merged.is_climax_close_only and not merged.peak_reverse_armed
    guard = execution._merge_guard_runtime_state(restored, guard)
    _plain(guard)
    if stop:
        if case == "full":
            sim.fill(stop.id)
        else:
            sim.complete_cancel(stop.id)
        guard.child = sim.get_order_by_id(stop.id)
    if case != "full":
        guard.last_exit_check = 0
        _trade(guard, now)
        _plain(guard)
        (order,) = sim.inspect_orders()
        assert Decimal(str(order.qty)) == (2 if case == "partial" else 3)
        sim.fill(order.id)
    assert len(sim.calls("submit_order")) == (0 if case == "full" else 1)
    assert sim.inspect_position(guard.symbol) is None
    assert not sim.inspect_orders()
    assert not _pending(farm, guard, now, expect_flat=True)
    assert _state(guard)[1] is None


def _check_unfilled(tmp_path: pathlib.Path, now: datetime, live: bool) -> None:
    farm, sim = _farm(tmp_path, now, live, qty="0")
    guard = execution._pending_entry_guard(
        next(iter(farm.lanes.values())),
        "waiting",
        "ZCLMX",
        "LONG",
        Decimal(98),
        Decimal(98),
        Decimal("0.015"),
        session_at(now),
        False,
        "SCANNER",
        "AUTONOMOUS",
        Decimal(3),
        None,
    )
    _scan(guard, now, {})
    before = guard._reconcile_state_payload()
    _trade(guard, now)
    assert guard._reconcile_state_payload() == before
    assert not guard.triggered and not guard.reverse_candidate and not sim.calls("submit_order")


def _fraction_visible(
    farm: pf.PaperFarmCoordinator, sim: FaultInjectingAlpacaSim, now: datetime
) -> None:
    session = session_at(now)
    positions = runner.refresh_accounts(farm, now, session, publish=False)
    assert not execution.adopt_unmanaged_broker_positions(
        farm, {}, positions=positions, session=session, now_utc=now
    )
    rows, _ = execution._coverage_rows(
        farm, {}, positions, {acct: [] for acct in farm.lanes}, session=session, now_utc=now
    )
    (row,) = rows
    assert row["mode"] == "UNPROTECTED:FRACTIONAL_ONLY"
    assert Decimal(row["fractional_unprotected_qty"]) == Decimal("0.25")
    assert Decimal(str(sim.get_open_position("ZCLMX").qty)) == Decimal("0.25")
    assert not sim.inspect_orders()


def _check_fraction_only(tmp_path: pathlib.Path, now: datetime, live: bool) -> None:
    farm, sim = _farm(tmp_path, now, live, qty="0.25")
    _fraction_visible(farm, sim, now)
    assert not sim.calls("submit_order")
    pending: dict[str, execution.PendingReverseCandidate] = {}
    execution._restore_reverse_queue(farm, pending, now_utc=now)
    assert not pending


def _check_fraction_exit(tmp_path: pathlib.Path, now: datetime, live: bool, stop: bool) -> None:
    farm, sim = _farm(tmp_path, now, live, qty="3.25")
    guard = _adopt(farm, now)
    if not stop:
        _scan(guard, now, {})
    before = _state(guard)
    _trade(guard, now, guard.stop if stop else _PRICE)
    if live and not stop:
        assert _state(guard) == before
        assert not sim.calls("submit_order")
        return
    (order,) = sim.inspect_orders()
    assert Decimal(str(order.qty)) == 3
    if not stop:
        _plain(guard)
    sim.fill(order.id)
    guard = _restart(farm, guard, now)
    _trade(guard, now)
    if live:
        _no_live_signal(guard, sim, now)
    assert guard.lifecycle_closed
    if not stop:
        _plain(guard)
    _trade(guard, now)
    assert not _pending(farm, guard, now)
    _fraction_visible(farm, sim, now)
    assert not execution.restore_guards(
        farm, runner.refresh_accounts(farm, now, session_at(now), publish=False), now_utc=now
    )
    assert len(sim.calls("submit_order")) == 1


@pytest.mark.usefixtures("no_live_broker_access")
def test_climax_reconcile_reverse_tick_supervision_and_guard_persistence(
    subtests: pytest.Subtests,
    tmp_path: pathlib.Path,
) -> None:
    """Tick supervision triggers flatten-first climax reverse; state survives DuckDB restore."""
    for instant in _climax_sessions():
        session = session_at(instant)
        if session == "OVERNIGHT":
            continue
        for live in (False, True):
            for cold in (False, True):
                for case in (
                    "row_gone",
                    "no_level_not_etb",
                    "no_level_unknown",
                    "current",
                    "upgrade",
                ):
                    with subtests.test(session=session, live=live, cold=cold, borrow=case):
                        root = tmp_path / session / str(live) / str(cold) / case
                        _check_borrow_recovery(root, instant, live, cold, case)
    _age_cases(subtests, tmp_path / "age", "legacy", 3600)
    for instant in _climax_sessions():
        for rebuild in (False, True):
            for case in ("long", "inverse", "short"):
                root = tmp_path / session_at(instant) / str(rebuild) / case
                with subtests.test(session=session_at(instant), rebuild=rebuild, case=case):
                    _check_missing_scan_row(root, instant, case, rebuild)
        for live in (False, True):
            root = tmp_path / session_at(instant) / ("live" if live else "paper")
            for case in ("verified", "unavailable", "unknown"):
                with subtests.test(session=session_at(instant), live=live, case=case):
                    _check_scan_trade(root / case, instant, live, case)
            with subtests.test(session=session_at(instant), live=live, case="borrow refresh"):
                _check_borrow_evidence_expires(root / "refresh", instant, live)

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
        scan_generation=sim.now.isoformat(),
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
            "shortable": True,
            "easy_to_borrow": True,
            "borrow_source": "alpaca_paper_asset",
        },
    )
    sim.set_price("NVDA", "142.20")
    execution.drive_guard_price(guard, Decimal("142.20"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    assert guard.peak_reverse_armed is False
    assert guard.reverse_flatten is False
    assert guard.reconcile_reverse_decision is None

    # 2. Fail-closed safety checks (unprotected shares, drawdown breaker, rate budget).
    base_req = guard._build_extreme_volume_reconcile_input(
        Decimal("144.00"), "RTH", now_utc=sim.now
    )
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
        scan_generation=sim.now.isoformat(),
        row_meta={
            "vwap_price": "139.00",
            "shortable": True,
            "easy_to_borrow": True,
            "borrow_source": "alpaca_paper_asset",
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
        scan_generation=sim.now.isoformat(),
        row_meta={
            "vwap_price": "133.00",
            "shortable": True,
            "easy_to_borrow": True,
            "borrow_source": "alpaca_paper_asset",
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


@pytest.mark.usefixtures("no_live_broker_access")
def test_unfilled_parent_never_journals_a_climax_reverse(
    subtests: pytest.Subtests,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    decisive_climax_request: conv.ExtremeVolumeReconcileInput,
) -> None:
    for instant in _climax_sessions():
        for live in (False, True):
            root = tmp_path / session_at(instant) / ("live" if live else "paper")
            with subtests.test(session=session_at(instant), live=live, case="unfilled"):
                _check_unfilled(root / "unfilled", instant, live)
            with subtests.test(session=session_at(instant), live=live, case="fraction only"):
                _check_fraction_only(root / "fraction", instant, live)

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
    monkeypatch.setattr(
        execution.Guard, "on_price", lambda *_: pytest.fail("No whole share to exit")
    )
    for filled in ("0", "0.25"):
        guard.parent.filled_qty = filled
        armed, decision, candidate = guard.maybe_trigger_extreme_volume_reconcile_reverse(
            decisive_climax_request
        )
        assert decision.should_reverse  # Market evidence qualifies; broker fill does not.
        assert not armed and candidate is None and not guard.reverse_flatten
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute("SELECT reverse_queue_state FROM paper_entry_decisions").fetchall() == [
            (None,)
        ]


@pytest.mark.usefixtures("no_live_broker_access")
def test_reverse_restart_after_exit_and_during_inflight_order(
    subtests: pytest.Subtests,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    decisive_climax_request: conv.ExtremeVolumeReconcileInput,
) -> None:
    _age_cases(subtests, tmp_path / "age", "return", 3601)
    for instant in _climax_sessions():
        for case in ("partial", "full", "breach", "gain"):
            with subtests.test(session=session_at(instant), race=case):
                _check_plain_close_race(tmp_path / session_at(instant) / case, instant, case)
        for live in (False, True):
            root = tmp_path / session_at(instant) / ("live" if live else "paper")
            for inverse in (False, True):
                with subtests.test(session=session_at(instant), live=live, inverse=inverse):
                    _check_restart_before_and_during_fill(
                        root / str(inverse), instant, live, inverse
                    )
            with subtests.test(session=session_at(instant), live=live, case="resting stop"):
                _check_stop_reservation(root / "stop", instant, live)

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
    assert guard.reconcile_context is None
    assert _state(guard)[0]["climax_evidence_age_seconds"] == "unknown"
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


@pytest.mark.usefixtures("no_live_broker_access")
def test_after_hours_non_etb_climax_reconcile_routes_inverse_etf_with_24x5_protection(
    subtests: pytest.Subtests,
    tmp_path: pathlib.Path,
) -> None:
    """Non-ETB AH climax reconcile triggers flatten-first -> NVDS with 24/5 collared stop."""
    _age_cases(subtests, tmp_path / "age", -5, 3599)
    for instant in _climax_sessions():
        for live in (False, True):
            root = tmp_path / session_at(instant) / ("live" if live else "paper")
            for case in ("inverse", "short"):
                with subtests.test(session=session_at(instant), live=live, case=case):
                    _check_scan_trade(root / case, instant, live, case)
            for stop in (False, True):
                with subtests.test(
                    session=session_at(instant), live=live, fraction=True, stop=stop
                ):
                    _check_fraction_exit(root / str(stop), instant, live, stop)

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


@pytest.mark.usefixtures("no_live_broker_access")
def test_extreme_volume_climax_reconcile_reverse_rejects_shallow_pullback_and_triggers_flatten_first(  # noqa: E501
    subtests: pytest.Subtests,
    tmp_path: pathlib.Path,
) -> None:
    """Reject shallow low-volume pullbacks; trigger flatten_first only on true climax breaks."""
    _age_cases(subtests, tmp_path / "age", "invalid", 26 * 3600, -6)
    for instant in _climax_sessions():
        session_root = tmp_path / session_at(instant)
        with subtests.test(session=session_at(instant), case="confirmation order"):
            _check_confirmation_precedes_every_close_only_reason(session_root / "order", instant)
        for live in (False, True):
            root = session_root / ("live" if live else "paper")
            for case in ("low_z", "level", "zero", "reserve"):
                with subtests.test(session=session_at(instant), live=live, case=case):
                    _check_scan_trade(root / case, instant, live, case)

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
