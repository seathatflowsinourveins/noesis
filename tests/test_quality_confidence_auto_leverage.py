"""Comprehensive M3 tests: PIT fundamental/liquidity quality & auto-leverage calibration."""

from __future__ import annotations

import hashlib
import pathlib
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import polars as pl
import pytest
from alpaca.trading.enums import AccountStatus, AssetExchange
from alpaca.trading.models import Asset, TradeAccount
from pydantic import ValidationError
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import risk as rk
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import runner

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

AS_OF_DATE = "2026-10-15"
AS_OF_NS = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000  # 2026-10-15T22:59:59.999999999Z
POSTWALL_NS = int(datetime(2026, 10, 16, 4, 15, 0, tzinfo=UTC).timestamp()) * 1_000_000_000


def _make_trade_account(
    *,
    equity: str = "100000",
    multiplier: str = "4",
) -> TradeAccount:
    eq_d = Decimal(equity)
    mult_d = Decimal(multiplier)
    return TradeAccount(
        id=uuid4(),
        account_number="ALPACA_TEST_M3",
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


def _mrna_profiles() -> tuple[conv.FundamentalQualityProfile, conv.LiquidityQualityProfile]:
    fund = conv.compute_fundamental_quality_profile(
        filer_category="Large accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("9900000000"),
        shares_outstanding=Decimal("399235889"),
        market_cap_usd=Decimal("94420000000"),
        short_interest_ratio=Decimal("0.0773"),
        short_exempt_ratio=Decimal("0.0037"),
        sec_pit_filings_count=56,
        recent_filing_forms=["8-K"] * 40 + ["10-Q"] * 11 + ["10-K"] * 4 + ["S-3ASR"],
        sec_accepted_ns=AS_OF_NS - 86_400_000_000_000,
        known_from_date="2026-10-12",
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("3560000000"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("250000"),
        session="RTH",
    )
    return fund, liq


def _midtier_profiles() -> tuple[conv.FundamentalQualityProfile, conv.LiquidityQualityProfile]:
    fund = conv.compute_fundamental_quality_profile(
        filer_category="Accelerated filer",
        entity_type="operating",
        public_float_usd=Decimal("550000000"),
        shares_outstanding=Decimal("45000000"),
        market_cap_usd=Decimal("2200000000"),
        short_interest_ratio=Decimal("0.0450"),
        short_exempt_ratio=Decimal("0.0040"),
        sec_pit_filings_count=14,
        recent_filing_forms=["8-K"] * 9 + ["10-Q"] * 4 + ["10-K"],
        sec_accepted_ns=AS_OF_NS - 86_400_000_000_000,
        known_from_date="2026-10-12",
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("30000000"),
        spread_bps=Decimal("12.0"),
        l1_depth_usd=Decimal("50000"),
        session="RTH",
    )
    return fund, liq


def _slgl_profiles() -> tuple[conv.FundamentalQualityProfile, conv.LiquidityQualityProfile]:
    fund = conv.compute_fundamental_quality_profile(
        filer_category="Non-accelerated filer<br>Smaller reporting company",
        entity_type="other",
        public_float_usd=None,
        shares_outstanding=Decimal("2786158"),
        market_cap_usd=Decimal("191400000"),
        short_interest_ratio=Decimal("0.0523"),
        short_exempt_ratio=Decimal("0.0193"),
        sec_pit_filings_count=79,
        recent_filing_forms=["6-K", "20-F", "424B3", "424B5", "F-3", "F-1", "EFFECT"],
        sec_accepted_ns=AS_OF_NS - 86_400_000_000_000,
        known_from_date="2026-10-12",
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    liq = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("2280000"),
        spread_bps=Decimal("25.0"),
        l1_depth_usd=Decimal("8000"),
        session="RTH",
    )
    return fund, liq


def test_risk_kernel_sha256_and_strict_m3_pydantic_contracts() -> None:
    """risk.py SHA-256 stays identical and M3 contracts enforce extra='forbid' & exact Decimal."""
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
    assert conv.RISK_KERNEL_SHA256 == EXPECTED_RISK_SHA256
    assert conv.AutoLeverageDecision is conv.MaxAutoLeverageDecision

    mrna_fund, mrna_liq = _mrna_profiles()
    with pytest.raises(ValidationError):
        conv.FundamentalQualityProfile.model_validate(
            mrna_fund.model_dump() | {"unexpected_field": 1}
        )
    with pytest.raises(ValidationError):
        conv.LiquidityQualityProfile.model_validate(mrna_liq.model_dump() | {"unexpected_field": 1})
    with pytest.raises(ValidationError):
        conv.EarlySecondBreakingPointSignal.model_validate(
            {
                "symbol": "MRNA",
                "trigger_interval": "1s",
                "breaking_point_stage": "EARLY_IGNITION",
                "volume_impulse_ratio": 6.5,
                "mtf_alignment_count": 5,
                "hit_1r_rate": 0.40,
                "stop_survival_rate": 0.25,
                "unexpected_field": True,
            }
        )
    with pytest.raises(ValidationError):
        conv.EarlySecondBreakingPointSignal(
            symbol="MRNA",
            volume_impulse_ratio=float("nan"),  # type: ignore[arg-type]
            mtf_alignment_count=5,
            hit_1r_rate=Decimal("0.4"),
            stop_survival_rate=Decimal("0.2"),
        )

    # Boundary float inputs convert cleanly to exact Decimal without binary float drift.
    sig = conv.EarlySecondBreakingPointSignal(
        symbol="mrna",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=6.5,  # type: ignore[arg-type]
        mtf_alignment_count=5,
        hit_1r_rate=0.3874,  # type: ignore[arg-type]
        hit_2r_rate=0.2452,  # type: ignore[arg-type]
        stop_survival_rate=0.1948,  # type: ignore[arg-type]
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
    )
    assert sig.symbol == "MRNA"
    assert sig.volume_impulse_ratio == Decimal("6.5")
    assert sig.hit_1r_rate == Decimal("0.3874")
    pb_inp = conv.early_second_signal_to_playback_input(sig)
    assert isinstance(pb_inp.volume_impulse_ratio, Decimal)
    assert pb_inp.hit_2r_rate == Decimal("0.2452")
    assert pb_inp.mtf_alignment_score == Decimal("100.0000")


def test_pit_validation_and_frame_builder_zero_lookahead() -> None:
    """PIT validator & Polars builder fail closed on lookahead, post-wall, and garbage rows."""
    # Direct validate_pit_timestamps lookahead & post-wall checks
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        conv.validate_pit_timestamps(
            as_of_ns=AS_OF_NS,
            sec_accepted_ns=AS_OF_NS + 1,
        )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        conv.validate_pit_timestamps(
            as_of_ns=AS_OF_NS,
            as_of_date="2026-10-10",
            known_from_date="2026-10-12",
        )
    with pytest.raises(ValueError, match="Post-wall"):
        conv.validate_pit_timestamps(
            as_of_ns=AS_OF_NS,
            as_of_date="2026-10-15",
            known_from_date="2026-10-16",
            enforce_prewall=True,
        )
    with pytest.raises(ValueError, match="Post-wall"):
        conv.FundamentalQualityProfile(
            fundamental_quality_score=Decimal("80"),
            known_from_date="2026-10-18",
        )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        conv.SymbolPlaybackQualityInput(
            symbol="MRNA",
            as_of_ns=AS_OF_NS,
            as_of_date="2026-10-10",
            known_from_date="2026-10-12",
        )

    # Synthetic Polars PIT lake replicating prewall-lake schema & edge cases
    sec_symbols_df = pl.DataFrame(
        [
            {
                "cik": 1682852,
                "symbol": "MRNA",
                "exchange": "NASDAQ",
                "name": "Moderna Inc",
                "sic": "2836",
                "category": "Large accelerated filer",
                "entity_type": "operating",
            },
            {
                "cik": 1684693,
                "symbol": "SLGL",
                "exchange": "NASDAQ",
                "name": "Sol-Gel Technologies Ltd",
                "sic": "2834",
                "category": "Non-accelerated filer<br>Smaller reporting company",
                "entity_type": "other",
            },
        ]
    )
    sec_float_df = pl.DataFrame(
        [
            {
                "cik": 1682852,
                "end": "2026-02-20",
                "value": 9_900_000_000.0,
                "filed": "2026-02-20",
                "form": "10-K",
                "accn": "a1",
            },
            # Garbage zero row filed later must be ignored!
            {
                "cik": 1682852,
                "end": "2026-06-30",
                "value": 0.0,
                "filed": "2026-08-01",
                "form": "10-Q",
                "accn": "a2",
            },
            # Future row filed on/after as_of_date must be ignored!
            {
                "cik": 1682852,
                "end": "2026-10-15",
                "value": 99_000_000_000.0,
                "filed": "2026-10-15",
                "form": "8-K",
                "accn": "a3",
            },
        ]
    )
    sec_shares_df = pl.DataFrame(
        [
            {
                "cik": 1682852,
                "end": "2026-07-31",
                "value": 399_235_889.0,
                "filed": "2026-08-05",
                "form": "10-Q",
                "accn": "s1",
            },
            {
                "cik": 1682852,
                "end": "2026-09-30",
                "value": -5.0,
                "filed": "2026-09-30",
                "form": "10-Q",
                "accn": "s2",
            },
            {
                "cik": 1684693,
                "end": "2026-03-19",
                "value": 2_786_158.0,
                "filed": "2026-03-20",
                "form": "20-F",
                "accn": "s3",
            },
        ]
    )
    sec_filings_df = pl.DataFrame(
        [
            {
                "cik": 1682852,
                "filed": "2026-08-05",
                "accepted": "2026-08-05T20:10:00.000Z",
                "form": "10-Q",
                "items": "",
            },
            {
                "cik": 1682852,
                "filed": "2026-05-05",
                "accepted": "2026-05-05T14:00:00.000Z",
                "form": "S-3ASR",
                "items": "",
            },
            # Post-wall leak in raw sec_filings (filed 10-15 but accepted 10-16) MUST be excluded!
            {
                "cik": 1682852,
                "filed": "2026-10-15",
                "accepted": "2026-10-16T04:15:00.000Z",
                "form": "S-1",
                "items": "",
            },
            # SLGL FPI dilution filings
            {
                "cik": 1684693,
                "filed": "2026-03-24",
                "accepted": "2026-03-24T12:00:00.000Z",
                "form": "424B5",
                "items": "",
            },
            {
                "cik": 1684693,
                "filed": "2026-02-10",
                "accepted": "2026-02-10T12:00:00.000Z",
                "form": "F-1",
                "items": "",
            },
            {
                "cik": 1684693,
                "filed": "2026-01-15",
                "accepted": "2026-01-15T12:00:00.000Z",
                "form": "F-3",
                "items": "",
            },
        ]
    )
    short_interest_df = pl.DataFrame(
        [
            {
                "settlement": "2026-09-30",
                "symbol": "MRNA",
                "market": "Q",
                "short_shares": 30_863_202.0,
                "known_from": "2026-10-12",
            },
            # Same-day known_from == as_of_date (post-close FINRA dissemination) must be excluded!
            {
                "settlement": "2026-09-30",
                "symbol": "MRNA",
                "market": "Q",
                "short_shares": 77_000_000.0,
                "known_from": "2026-10-15",
            },
            # Corrupt row with known_from <= settlement must be excluded
            {
                "settlement": "2026-10-15",
                "symbol": "MRNA",
                "market": "Q",
                "short_shares": 99_000_000.0,
                "known_from": "2026-10-14",
            },
            # Post-wall leak row must be excluded
            {
                "settlement": "2026-10-15",
                "symbol": "MRNA",
                "market": "Q",
                "short_shares": 88_000_000.0,
                "known_from": "2026-10-26",
            },
            {
                "settlement": "2026-09-30",
                "symbol": "SLGL",
                "market": "Q",
                "short_shares": 145_819.0,
                "known_from": "2026-10-12",
            },
        ]
    )
    short_volume_df = pl.DataFrame(
        [
            # Multi-market rows on 2026-10-14 (< as_of_date) -> aggregated per (day, symbol)
            {
                "day": "2026-10-14",
                "symbol": "MRNA",
                "short_volume": 1000.0,
                "short_exempt_volume": 3.0,
                "total_volume": 1000.0,
                "market": "Q",
            },
            {
                "day": "2026-10-14",
                "symbol": "MRNA",
                "short_volume": 1000.0,
                "short_exempt_volume": 5.0,
                "total_volume": 1000.0,
                "market": "N",
            },
            # Same-day 2026-10-15 row is lookahead and MUST be excluded!
            {
                "day": "2026-10-15",
                "symbol": "MRNA",
                "short_volume": 9000.0,
                "short_exempt_volume": 5000.0,
                "total_volume": 10000.0,
                "market": "Q",
            },
            {
                "day": "2026-10-14",
                "symbol": "SLGL",
                "short_volume": 400.0,
                "short_exempt_volume": 20.0,
                "total_volume": 1000.0,
                "market": "Q",
            },
        ]
    )
    daily_baselines_df = pl.DataFrame(
        [
            {
                "symbol": "MRNA",
                "trade_date": "2026-10-14",
                "mean_20d_dvol": 3_560_000_000.0,
                "raw_close": 236.50,
            },
            # Same-day 2026-10-15 close/dvol MUST be excluded to avoid intraday close leakage!
            {
                "symbol": "MRNA",
                "trade_date": "2026-10-15",
                "mean_20d_dvol": 99_000_000_000.0,
                "raw_close": 999.0,
            },
            {
                "symbol": "SLGL",
                "trade_date": "2026-10-14",
                "mean_20d_dvol": 2_280_000.0,
                "raw_close": 68.70,
            },
        ]
    )

    mrna_fund, mrna_liq = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="MRNA",
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
        sec_symbols_df=sec_symbols_df,
        sec_float_df=sec_float_df,
        sec_shares_df=sec_shares_df,
        sec_filings_df=sec_filings_df,
        short_interest_df=short_interest_df,
        short_volume_df=short_volume_df,
        daily_baselines_df=daily_baselines_df,
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("250000"),
    )
    assert mrna_fund.public_float_usd == Decimal("9900000000")
    assert mrna_fund.shares_outstanding == Decimal("399235889")
    assert mrna_fund.sec_pit_filings_count == 2  # S-1 on 2026-10-16 excluded!
    assert mrna_fund.dilution_risk_flag is False
    assert mrna_fund.short_exempt_ratio == Decimal("0.004000")  # (3+5)/(1000+1000), 10-15 excluded!
    assert mrna_fund.known_from_date == "2026-10-12"
    assert mrna_liq is not None
    assert mrna_liq.dollar_vol_20d_usd == Decimal("3560000000.0000")

    slgl_fund, slgl_liq = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="SLGL",
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
        sec_symbols_df=sec_symbols_df,
        sec_float_df=sec_float_df,
        sec_shares_df=sec_shares_df,
        sec_filings_df=sec_filings_df,
        short_interest_df=short_interest_df,
        short_volume_df=short_volume_df,
        daily_baselines_df=daily_baselines_df,
        spread_bps=Decimal("25.0"),
        l1_depth_usd=Decimal("8000"),
    )
    assert slgl_fund.public_float_usd is None
    assert slgl_fund.dilution_risk_flag is True  # F-1, F-3, 424B5 detected!
    assert slgl_fund.fundamental_quality_score < Decimal("35")
    assert slgl_liq is not None
    assert slgl_liq.liquidity_quality_score < Decimal("30")
    assert mrna_fund.fundamental_quality_score > slgl_fund.fundamental_quality_score

    # Explicit 0.0 baseline must NOT fall back to raw_dvol / split_close via Python truthiness.
    zero_baseline_df = pl.DataFrame(
        [
            {
                "symbol": "ZERO",
                "trade_date": "2026-10-14",
                "mean_20d_dvol": 0.0,
                "raw_dvol": 500_000_000.0,
                "raw_close": 0.0,
                "split_close": 25.0,
            }
        ]
    )
    zero_fund, zero_liq = conv.build_pit_fundamental_and_liquidity_profiles_from_frames(
        symbol="ZERO",
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
        daily_baselines_df=zero_baseline_df,
    )
    assert zero_fund.market_cap_usd is None
    assert zero_liq is not None
    assert zero_liq.dollar_vol_20d_usd == Decimal("0.0000")


def test_liquidity_scoring_avoids_25m_premature_saturation() -> None:
    """$3.56B MRNA-caliber liquidity strictly outscores $25M and thin L1 depth is penalized."""
    liq_25m = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("25000000"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("100000"),
    )
    liq_3b = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("3560000000"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("100000"),
    )
    liq_thin_l1 = conv.compute_liquidity_quality_profile(
        dollar_vol_20d_usd=Decimal("3560000000"),
        spread_bps=Decimal("5.0"),
        l1_depth_usd=Decimal("5000"),
    )
    assert liq_3b.liquidity_quality_score > liq_25m.liquidity_quality_score
    assert liq_3b.liquidity_quality_score > liq_thin_l1.liquidity_quality_score


def test_mrna_vs_midtier_vs_slgl_vs_scarce_monotonic_calibration() -> None:
    """MRNA earns MAX_AUTO_LEVERAGE, mid-tier earns STANDARD, SLGL & scarce (<100 sess) <= 0.50x."""
    mrna_fund, mrna_liq = _mrna_profiles()
    mid_fund, mid_liq = _midtier_profiles()
    slgl_fund, slgl_liq = _slgl_profiles()

    mrna_sig = conv.EarlySecondBreakingPointSignal(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("6.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        n_reconcile_events=24,
        hit_1r_rate=Decimal("0.3874"),
        hit_2r_rate=Decimal("0.2452"),
        stop_survival_rate=Decimal("0.1948"),
        rule612_boundary_crossed=False,
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
        natr_pct=Decimal("0.0017"),
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.2"),
        vol_zscore=Decimal("3.5"),
        move_from_open_pct=Decimal("2.8"),
        session_count=700,
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("80.0"),
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    mid_sig = conv.EarlySecondBreakingPointSignal(
        symbol="NTNX",
        side="LONG",
        session="RTH",
        trigger_interval="15s",
        breaking_point_stage="CRITICAL_BREAKOUT",
        volume_impulse_ratio=Decimal("3.0"),
        mtf_alignment_count=4,
        intervals_available_count=5,
        n_ignition_events=60,
        n_reconcile_events=5,
        hit_1r_rate=Decimal("0.45"),
        hit_2r_rate=Decimal("0.16"),
        stop_survival_rate=Decimal("0.35"),
        rule612_boundary_crossed=False,
        fundamental_quality=mid_fund,
        liquidity_quality=mid_liq,
        natr_pct=Decimal("0.015"),
        tod_rvol=Decimal("2.2"),
        bar_vol_ratio=Decimal("3.0"),
        vol_zscore=Decimal("2.5"),
        move_from_open_pct=Decimal("2.4"),
        session_count=200,
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("70.0"),
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    slgl_sig = conv.EarlySecondBreakingPointSignal(
        symbol="SLGL",
        side="LONG",
        session="RTH",
        trigger_interval="1m",
        breaking_point_stage="POST_CRITICAL_CONTINUATION",
        volume_impulse_ratio=Decimal("4.0"),
        mtf_alignment_count=3,
        intervals_available_count=4,
        n_ignition_events=216,
        n_reconcile_events=10,
        hit_1r_rate=Decimal("0.3981"),
        hit_2r_rate=Decimal("0.2315"),
        stop_survival_rate=Decimal("0.0741"),
        rule612_boundary_crossed=True,
        fundamental_quality=slgl_fund,
        liquidity_quality=slgl_liq,
        natr_pct=Decimal("0.0135"),
        tod_rvol=Decimal("3.0"),
        bar_vol_ratio=Decimal("3.8"),
        vol_zscore=Decimal("3.0"),
        move_from_open_pct=Decimal("4.0"),
        session_count=699,
        macro_regime=1,
        stress_vix_level=Decimal("16.0"),
        research_conviction_score=Decimal("40.0"),
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    # HONA-caliber session-scarce profile (< 100 sessions despite strong win rate & dvol)
    hona_sig = conv.EarlySecondBreakingPointSignal(
        symbol="HONA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("5.0"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=44,
        hit_1r_rate=Decimal("0.7727"),
        hit_2r_rate=Decimal("0.6818"),
        stop_survival_rate=Decimal("0.6364"),
        fundamental_quality=mid_fund,
        liquidity_quality=conv.compute_liquidity_quality_profile(
            dollar_vol_20d_usd=Decimal("480000000"),
            spread_bps=Decimal("3.0"),
            l1_depth_usd=Decimal("150000"),
        ),
        session_count=77,
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )

    mrna_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mrna_sig)
    )
    mid_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mid_sig)
    )
    slgl_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(slgl_sig)
    )
    hona_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(hona_sig)
    )

    assert mrna_conf.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert mid_conf.leverage_tier == "STANDARD_CONVICTION"
    assert slgl_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_conf.dilution_risk_flag is True
    assert "DILUTION_RISK_FLAGGED" in slgl_conf.reasons
    assert "RULE612_BOUNDARY_CROSSED" in slgl_conf.reasons
    assert hona_conf.scarcity_penalized is True
    assert hona_conf.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert "SCARCE_SESSION_COVERAGE" in hona_conf.reasons

    assert mrna_conf.confidence_score > mid_conf.confidence_score > slgl_conf.confidence_score
    assert (
        mrna_conf.symbol_quality_score
        > mid_conf.symbol_quality_score
        > slgl_conf.symbol_quality_score
    )

    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000", multiplier="4"))
    assert snap is not None
    mrna_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=AS_OF_NS,
            sec_accepted_ns=mrna_fund.sec_accepted_ns,
            entry_price=Decimal("236.50"),
            research_conviction_score=Decimal("85.0"),
            realized_vol_annual=Decimal("0.22"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        mrna_conf,
        margin_snapshot=snap,
        asset_policy=conv.extract_asset_margin_policy(_make_asset("MRNA"), side="LONG"),
        prefer_etf_proxy=False,
    )
    mid_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="NTNX",
            as_of_ns=AS_OF_NS,
            entry_price=Decimal("69.98"),
            research_conviction_score=Decimal("70.0"),
            realized_vol_annual=Decimal("0.25"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        mid_conf,
        margin_snapshot=snap,
        asset_policy=conv.extract_asset_margin_policy(_make_asset("NTNX"), side="LONG"),
        prefer_etf_proxy=False,
    )
    slgl_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="SLGL",
            as_of_ns=AS_OF_NS,
            entry_price=Decimal("68.70"),
            research_conviction_score=Decimal("40.0"),
            realized_vol_annual=Decimal("0.45"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        slgl_conf,
        margin_snapshot=snap,
        asset_policy=conv.extract_asset_margin_policy(_make_asset("SLGL"), side="LONG"),
        prefer_etf_proxy=False,
    )
    hona_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="HONA",
            as_of_ns=AS_OF_NS,
            entry_price=Decimal("163.11"),
            research_conviction_score=Decimal("75.0"),
            realized_vol_annual=Decimal("0.25"),
            target_vol_annual=Decimal("0.30"),
            session="RTH",
            natr_pct=Decimal("0.015"),
        ),
        hona_conf,
        margin_snapshot=snap,
        asset_policy=conv.extract_asset_margin_policy(_make_asset("HONA"), side="LONG"),
        prefer_etf_proxy=False,
    )

    assert mrna_dec.tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert Decimal("0") < mrna_dec.initial_tranche_leverage <= Decimal("1.00")
    assert mrna_dec.max_permitted_leverage == Decimal("4.0000")
    assert mrna_dec.arm_house_money_pyramid is True

    assert mid_dec.tier == "STANDARD_CONVICTION"
    assert mid_dec.max_permitted_leverage <= Decimal("2.00")
    assert mrna_dec.max_permitted_leverage > mid_dec.max_permitted_leverage

    assert slgl_dec.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_dec.max_permitted_leverage <= Decimal("0.50")
    assert (
        slgl_dec.initial_tranche_leverage
        < mid_dec.initial_tranche_leverage
        < mrna_dec.initial_tranche_leverage
    )
    assert hona_dec.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert hona_dec.max_permitted_leverage <= Decimal("0.50")

    # Closed session & tripped drawdown breaker force DISARMED -> 0
    closed_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=AS_OF_NS,
            entry_price=Decimal("236.50"),
            research_conviction_score=Decimal("85.0"),
            session="CLOSED",
        ),
        mrna_conf,
    )
    assert closed_dec.tier == "DISARMED"
    assert closed_dec.initial_tranche_leverage == Decimal("0.0000")
    assert closed_dec.max_permitted_leverage == Decimal("0.0000")
    assert closed_dec.sized_shares == 0

    breaker = rk.DailyDrawdownBreaker(Decimal("100000"))
    assert not breaker.update(realized_pnl=Decimal("-1500"))
    tripped_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=AS_OF_NS,
            entry_price=Decimal("236.50"),
            research_conviction_score=Decimal("85.0"),
            session="RTH",
        ),
        mrna_conf,
        drawdown_breaker=breaker,
    )
    assert tripped_dec.tier == "DISARMED"
    assert tripped_dec.sized_shares == 0


def test_finra4210_house_money_pyramid_and_regt_trim_invariants() -> None:
    """FINRA 4210 0.75/0.90 floors, zero ETF margin stacking, BE+fee lock, and 15:50 ET trim."""
    tqqq_pol = conv.extract_asset_margin_policy(_make_asset("TQQQ"), side="LONG")
    sqqq_pol = conv.extract_asset_margin_policy(_make_asset("SQQQ"), side="LONG")
    assert tqqq_pol.finra_floor_mmr == Decimal("0.75")
    assert sqqq_pol.finra_floor_mmr == Decimal("0.90")

    mrna_fund, mrna_liq = _mrna_profiles()
    qqq_conf = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="QQQ",
            session="RTH",
            spread_bps=Decimal("2.0"),
            dollar_vol_usd=Decimal("10000000000"),
            mtf_alignment_score=Decimal("92.0"),
            tod_rvol=Decimal("3.0"),
            bar_vol_ratio=Decimal("4.0"),
            vol_zscore=Decimal("3.5"),
            move_from_open_pct=Decimal("2.0"),
            n_ignition_events=300,
            ignition_1r_hit_rate=Decimal("0.60"),
            hit_2r_rate=Decimal("0.30"),
            ignition_stop_survival_rate=Decimal("0.55"),
            session_count=700,
            fundamental_quality=mrna_fund,
            liquidity_quality=mrna_liq,
            research_conviction_score=Decimal("90.0"),
        )
    )
    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000", multiplier="4"))
    assert snap is not None
    etf_dec = conv.resolve_quality_confidence_auto_leverage(
        conv.ConvictionSignalInput(
            symbol="QQQ",
            as_of_ns=AS_OF_NS,
            entry_price=Decimal("480.00"),
            research_conviction_score=Decimal("90.0"),
            session="RTH",
        ),
        qqq_conf,
        margin_snapshot=snap,
        prefer_etf_proxy=True,
    )
    assert etf_dec.is_leveraged_or_inverse is True
    assert etf_dec.resolved_symbol == "TQQQ"
    assert etf_dec.max_permitted_leverage == Decimal("1.00")
    assert etf_dec.arm_house_money_pyramid is False

    # House-money pyramid blocked until Tier 1 BE+fee stop lock; allowed afterward with <= 1.50% DD.
    mrna_pol = conv.extract_asset_margin_policy(_make_asset("MRNA"), side="LONG")
    pyr_unlocked = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=400,
            avg_entry_price=Decimal("236.50"),
            current_price=Decimal("242.00"),
            current_stop_price=Decimal("235.00"),  # below BE+fee
            current_lock_tier=1,
            macro_regime=1,
            research_conviction_score=Decimal("90"),
        ),
        margin_snapshot=snap,
        asset_policy=mrna_pol,
    )
    assert pyr_unlocked.allowed is False
    assert pyr_unlocked.blocked_reason == "EXISTING_STOP_BELOW_BREAKEVEN_PLUS_FEE"

    pyr_locked = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=400,
            avg_entry_price=Decimal("236.50"),
            current_price=Decimal("244.00"),
            current_stop_price=Decimal("239.00"),  # strictly above BE+fee
            current_lock_tier=1,
            macro_regime=1,
            research_conviction_score=Decimal("90"),
        ),
        margin_snapshot=snap,
        asset_policy=mrna_pol,
    )
    assert pyr_locked.allowed is True
    assert pyr_locked.worst_case_account_drawdown_pct <= rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert pyr_locked.unprotected_shares_count == 0

    # 15:50 ET Reg-T trim trims 4.00x intraday exposure down <= 2.00x overnight cap
    trim_plan = conv.plan_eod_regt_trim(
        symbol="MRNA",
        side="LONG",
        current_qty=1600,
        mark_price=Decimal("250.00"),  # $400,000 = 4.00x equity
        snapshot=snap,
        asset_policy=mrna_pol,
        minute_of_day_et=conv.DEFAULT_EOD_REGT_TRIM_MINUTE_ET,
    )
    assert trim_plan.trim_required is True
    assert trim_plan.remaining_notional_usd <= Decimal("200000.0000")
    assert trim_plan.unprotected_shares_count == 0


def test_paper_farm_quality_classification_and_lane_entry_plan(tmp_path: pathlib.Path) -> None:
    """paper_farm classifies MRNA Tier-1 vs SLGL Tier-3 (qty=1) and propagates PIT checks."""
    mrna_fund, mrna_liq = _mrna_profiles()
    slgl_fund, slgl_liq = _slgl_profiles()
    # Item 834: a signal synthesized for an opportunity admits no filing accepted after the
    # close of the last fit session, so these two are filed inside the fit window.
    fit_window_filing = {
        "sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS - 86_400_000_000_000,
        "known_from_date": "2026-09-28",
    }
    mrna_fund = mrna_fund.model_copy(update=fit_window_filing)
    slgl_fund = slgl_fund.model_copy(update=fit_window_filing)

    q_mrna = pf.classify_symbol_liquidity_quality(
        {
            "symbol": "MRNA",
            "last_price": Decimal("236.50"),
            "fundamental_quality": mrna_fund,
            "liquidity_quality": mrna_liq,
        }
    )
    assert q_mrna["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert q_mrna["live_qty_cap_one"] is False
    assert q_mrna["max_leverage_cap"] == Decimal("4.00")

    q_slgl = pf.classify_symbol_liquidity_quality(
        {
            "symbol": "SLGL",
            "last_price": Decimal("68.70"),
            "fundamental_quality": slgl_fund,
            "liquidity_quality": slgl_liq,
            "rule612_boundary_crossed": True,
        }
    )
    assert q_slgl["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert q_slgl["live_qty_cap_one"] is True
    assert q_slgl["max_leverage_cap"] <= Decimal("0.50")
    for expected_reason in ("DILUTION_RISK", "RULE612_BOUNDARY_CROSSED", "THIN_L1_DEPTH"):
        assert expected_reason in q_slgl["reasons"]

    # High-dvol ticker with dilution_risk_flag or thin L1 depth is still demoted to TIER_3.
    q_diluted_mega = pf.classify_symbol_liquidity_quality(
        {
            "symbol": "DILU",
            "last_price": Decimal("45.00"),
            "dollar_vol": Decimal("250000000"),
            "spread_bps": Decimal("4.0"),
            "dilution_risk_flag": True,
            "l1_depth_usd": Decimal("10000"),
        }
    )
    assert q_diluted_mega["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert q_diluted_mega["live_qty_cap_one"] is True

    # PaperFarmCoordinator + AlpacaSim entry plan comparison: MRNA vs SLGL
    sim = FaultInjectingAlpacaSim(session="RTH")
    sim_pa2 = FaultInjectingAlpacaSim(session="RTH")
    sim_pa3 = FaultInjectingAlpacaSim(session="RTH")
    for s in (sim, sim_pa2, sim_pa3):
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset("MRNA", marginable=True, margin_requirement_long="25")
        s.set_asset("SLGL", marginable=True, margin_requirement_long="25")
    paper_dir = tmp_path / "paper_m3"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": sim_pa2,
            "ALPACA_PA3": sim_pa3,
        },
    )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)

    mrna_es = conv.EarlySecondBreakingPointSignal(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("6.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        hit_1r_rate=Decimal("0.3874"),
        hit_2r_rate=Decimal("0.2452"),
        stop_survival_rate=Decimal("0.1948"),
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
        natr_pct=Decimal("0.015"),
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.2"),
        vol_zscore=Decimal("3.5"),
        move_from_open_pct=Decimal("2.8"),
        session_count=700,
        research_conviction_score=Decimal("85.0"),
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    slgl_es = conv.EarlySecondBreakingPointSignal(
        symbol="SLGL",
        side="LONG",
        session="RTH",
        trigger_interval="1m",
        breaking_point_stage="POST_CRITICAL_CONTINUATION",
        volume_impulse_ratio=Decimal("4.0"),
        mtf_alignment_count=3,
        intervals_available_count=4,
        n_ignition_events=216,
        hit_1r_rate=Decimal("0.3981"),
        hit_2r_rate=Decimal("0.2315"),
        stop_survival_rate=Decimal("0.0741"),
        rule612_boundary_crossed=True,
        fundamental_quality=slgl_fund,
        liquidity_quality=slgl_liq,
        natr_pct=Decimal("0.015"),
        tod_rvol=Decimal("3.0"),
        bar_vol_ratio=Decimal("3.8"),
        vol_zscore=Decimal("3.0"),
        move_from_open_pct=Decimal("4.0"),
        session_count=699,
        research_conviction_score=Decimal("40.0"),
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )

    mrna_plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="MRNA",
        side="LONG",
        session="RTH",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            "MRNA": {
                "last_price": Decimal("236.50"),
                "natr_pct": Decimal("0.015"),
                "spread_bps": Decimal("5.0"),
                "fundamental_quality": mrna_fund,
                "liquidity_quality": mrna_liq,
                "asset_margin_policy": conv.extract_asset_margin_policy(
                    _make_asset("MRNA"), side="LONG"
                ),
            }
        },
        early_second_signal=mrna_es,
        symbol_lock=farm.symbol_lock,
    )
    assert mrna_plan is not None
    assert mrna_plan.opportunity_leverage is not None
    assert mrna_plan.opportunity_leverage.tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert mrna_plan.opportunity_leverage.max_permitted_leverage == Decimal("4.0000")
    assert mrna_plan.symbol_quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert mrna_plan.qty > 1
    assert mrna_plan.paper_only is True and mrna_plan.live_execution_enabled is False

    slgl_plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="SLGL",
        side="LONG",
        session="RTH",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            "SLGL": {
                "last_price": Decimal("68.70"),
                "natr_pct": Decimal("0.015"),
                "spread_bps": Decimal("25.0"),
                "fundamental_quality": slgl_fund,
                "liquidity_quality": slgl_liq,
                "rule612_boundary_crossed": True,
                "asset_margin_policy": conv.extract_asset_margin_policy(
                    _make_asset("SLGL"), side="LONG"
                ),
            }
        },
        early_second_signal=slgl_es,
        symbol_lock=farm.symbol_lock,
    )
    assert slgl_plan is not None
    assert slgl_plan.opportunity_leverage is not None
    assert slgl_plan.opportunity_leverage.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_plan.opportunity_leverage.max_permitted_leverage <= Decimal("0.50")
    assert slgl_plan.symbol_quality_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert slgl_plan.qty == 1

    # Post-wall as_of_ns in market_rows must fail closed during synthesis.
    mrna_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mrna_es)
    )
    with pytest.raises(ValueError, match="Post-wall"):
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol="MRNA",
            side="LONG",
            session="RTH",
            market_rows={"MRNA": {"last_price": Decimal("236.50"), "as_of_ns": POSTWALL_NS}},
            opportunity=mrna_opp,
        )


def test_pit_as_of_date_lookahead_bypass_fails_closed(tmp_path: pathlib.Path) -> None:
    """as_of_date with as_of_ns=None or mismatch fails closed on future sec_accepted_ns."""
    future_sec_ns = 1791633600000000000  # 2026-10-10T12:00:00Z
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        conv.validate_pit_timestamps(
            as_of_ns=conv.PREWALL_CUTOFF_UTC_NS,
            as_of_date="2025-06-01",
            sec_accepted_ns=future_sec_ns,
        )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        conv.validate_pit_timestamps(
            as_of_ns=conv.PREWALL_CUTOFF_UTC_NS,
            as_of_date="2025-06-01",
        )
    with pytest.raises(ValidationError):
        conv.FundamentalQualityProfile(
            fundamental_quality_score=Decimal("90"),
            as_of_date="2025-06-01",
            sec_accepted_ns=future_sec_ns,
        )
    unscoped_future_fund = conv.FundamentalQualityProfile(
        fundamental_quality_score=Decimal("90"),
        sec_accepted_ns=future_sec_ns,
    )
    with pytest.raises(ValidationError):
        conv.EarlySecondBreakingPointSignal(
            symbol="MRNA",
            volume_impulse_ratio=Decimal("5.0"),
            mtf_alignment_count=5,
            hit_1r_rate=Decimal("0.45"),
            stop_survival_rate=Decimal("0.30"),
            as_of_date="2025-06-01",
            fundamental_quality=unscoped_future_fund,
        )
    with pytest.raises(ValidationError):
        conv.SymbolPlaybackQualityInput(
            symbol="MRNA",
            as_of_date="2025-06-01",
            sec_accepted_ns=future_sec_ns,
        )

    sim = FaultInjectingAlpacaSim(session="RTH")
    sim_pa2 = FaultInjectingAlpacaSim(session="RTH")
    sim_pa3 = FaultInjectingAlpacaSim(session="RTH")
    for s in (sim, sim_pa2, sim_pa3):
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset("MRNA", marginable=True, margin_requirement_long="25")
    paper_dir = tmp_path / "paper_pit_bypass"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={"ALPACA_PA1": sim, "ALPACA_PA2": sim_pa2, "ALPACA_PA3": sim_pa3},
    )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    mrna_fund, mrna_liq = _mrna_profiles()
    mrna_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(
            conv.EarlySecondBreakingPointSignal(
                symbol="MRNA",
                side="LONG",
                session="RTH",
                volume_impulse_ratio=Decimal("6.5"),
                mtf_alignment_count=5,
                n_ignition_events=500,
                hit_1r_rate=Decimal("0.45"),
                hit_2r_rate=Decimal("0.25"),
                stop_survival_rate=Decimal("0.30"),
                fundamental_quality=mrna_fund,
                liquidity_quality=mrna_liq,
                session_count=500,
                as_of_ns=AS_OF_NS,
                as_of_date=AS_OF_DATE,
            )
        )
    )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol="MRNA",
            side="LONG",
            session="RTH",
            market_rows={
                "MRNA": {
                    "last_price": Decimal("236.50"),
                    "as_of_date": "2025-06-01",
                    "sec_accepted_ns": future_sec_ns,
                }
            },
            opportunity=mrna_opp,
        )

    # Normal winter ET after-hours timestamp on as_of_date (19:30 ET = next UTC day 00:30Z) works.
    et_after_hours_ns = int(datetime(2026, 1, 16, 0, 30, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    et_sec_ns = int(datetime(2026, 1, 15, 21, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    conv.validate_pit_timestamps(
        as_of_ns=et_after_hours_ns,
        as_of_date="2026-01-15",
        sec_accepted_ns=et_sec_ns,
    )


def test_zero_edge_and_sub_threshold_impulse_blocked_from_max_leverage() -> None:
    """Zero/low playback edge and sub-2.5x impulse ratio cannot earn MAX_AUTO_LEVERAGE."""
    mrna_fund, mrna_liq = _mrna_profiles()
    for hit_1r, hit_2r, surv in [
        ("0.00", "0.00", "0.00"),
        ("0.05", "0.01", "0.02"),
    ]:
        zero_edge_sig = conv.EarlySecondBreakingPointSignal(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            trigger_interval="1s",
            breaking_point_stage="EARLY_IGNITION",
            volume_impulse_ratio=Decimal("6.5"),
            mtf_alignment_count=5,
            intervals_available_count=5,
            n_ignition_events=100,
            hit_1r_rate=Decimal(hit_1r),
            hit_2r_rate=Decimal(hit_2r),
            stop_survival_rate=Decimal(surv),
            fundamental_quality=mrna_fund,
            liquidity_quality=mrna_liq,
            tod_rvol=Decimal("3.2"),
            bar_vol_ratio=Decimal("4.2"),
            vol_zscore=Decimal("3.5"),
            move_from_open_pct=Decimal("2.8"),
            session_count=700,
            research_conviction_score=Decimal("90.0"),
            as_of_ns=AS_OF_NS,
            as_of_date=AS_OF_DATE,
        )
        zero_res = conv.evaluate_symbol_opportunity_confidence(
            conv.early_second_signal_to_playback_input(zero_edge_sig)
        )
        assert zero_res.playback_edge_confidence < Decimal("0.15")
        assert zero_res.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
        assert zero_res.confidence_score < Decimal("0.50")
        assert "LOW_PLAYBACK_EDGE_CONFIDENCE" in zero_res.reasons

    # Mediocre edge (0.15 <= playback_edge_confidence < 0.35) cannot pass high_quality_gate.
    mediocre_sig = conv.EarlySecondBreakingPointSignal(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("6.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=100,
        hit_1r_rate=Decimal("0.30"),
        hit_2r_rate=Decimal("0.14"),
        stop_survival_rate=Decimal("0.18"),
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
        session_count=700,
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    mediocre_res = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(mediocre_sig)
    )
    assert Decimal("0.15") <= mediocre_res.playback_edge_confidence < Decimal("0.35")
    assert mediocre_res.leverage_tier == "STANDARD_CONVICTION"

    # Sub-2.5x volume_impulse_ratio in calibrated_m3_mode must NOT confirm early extreme volume.
    sub25_sig = conv.EarlySecondBreakingPointSignal(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("2.4"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=500,
        hit_1r_rate=Decimal("0.55"),
        hit_2r_rate=Decimal("0.30"),
        stop_survival_rate=Decimal("0.45"),
        fundamental_quality=mrna_fund,
        liquidity_quality=mrna_liq,
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.2"),
        vol_zscore=Decimal("3.5"),
        move_from_open_pct=Decimal("2.8"),
        session_count=700,
        as_of_ns=AS_OF_NS,
        as_of_date=AS_OF_DATE,
    )
    sub25_res = conv.evaluate_symbol_opportunity_confidence(
        conv.early_second_signal_to_playback_input(sub25_sig)
    )
    assert sub25_res.early_extreme_volume_confirmed is False
    assert sub25_res.leverage_tier != "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
