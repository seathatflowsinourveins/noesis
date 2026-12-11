"""Unit and integration tests for ADR-0043 M4 catalyst coordination across auto-entry,
two-stage Long/Short auto-leverage, lossless trailing, scanner, paper farm, and execution.
"""

from __future__ import annotations

import ast
import hashlib
import pathlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.data.enums import DataFeed
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim
from tests.test_execution_auto_reverse_reentry import _make_farm

from tier0_sota import catalysts as cat
from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import risk as rk
from tier0_sota.live import execution, paper_farm, scanner

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PREWALL_NS = cat.MAX_PREWALL_NS - 3_600_000_000_000  # 2026-10-15T22:59:59.999999999Z
POSTWALL_NS = cat.MAX_PREWALL_NS + 1  # 2026-10-16T00:00:00.000000000Z
# Item 834: an entry plan takes no catalyst known after the close of the last fit session, so
# the tests of what a taken catalyst does stamp theirs one hour before that close.
FIT_NS = disc.FIT_END_CLOSE_UTC_NS - 3_600_000_000_000  # 2026-10-01T23:00:00Z

_FORBIDDEN_HOT_PATH_IMPORTS = frozenset(
    {
        "anthropic",
        "openai",
        "litellm",
        "langchain",
        "langgraph",
        "crewai",
        "autogen",
        "claude_agent_sdk",
        "pydantic_ai",
        "dspy",
        "inspect_ai",
        "mcp",
        "catalyst_research",
        "xerj",
        "urllib",
        "http",
        "socket",
        "websockets",
        "requests",
        "httpx",
        "aiohttp",
    }
)


def _extract_top_level_imports(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
            found.add(node.module)
    return found


def _make_factor(**overrides: object) -> cat.PrePlannedCatalystFactorV1:
    base: dict[str, object] = {
        "symbol": "NVDA",
        "as_of_ns": PREWALL_NS,
        "known_at_ns": PREWALL_NS - 600_000_000_000,
        "prewall_enforced": True,
        "long_incentive_score": Decimal("88.00"),
        "short_incentive_score": Decimal("10.00"),
        "net_directional_bias": Decimal("0.78"),
        "auto_leverage_multiplier_cap": Decimal("2.00"),
        "binary_event_haircut": Decimal("0.00"),
        "event_blackout_active": False,
        "trailing_tightness_mult": Decimal("1.10"),
        "archetype_hint": "EARLY_EP_MOMENTUM_BURST",
        "active_event_ids": ("evt-fda-001",),
        "citation_ids": ("cit-openfda-001",),
    }
    base.update(overrides)
    return cat.PrePlannedCatalystFactorV1.model_validate(base)


def _make_signal(**overrides: object) -> conv.ConvictionSignalInput:
    base: dict[str, object] = {
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "as_of_ns": PREWALL_NS,
        "sec_accepted_ns": PREWALL_NS - 600_000_000_000,
        "prewall_cutoff_date": "2026-10-15",
        "enforce_prewall": True,
        "research_conviction_score": Decimal("86.00"),
        "thesis_horizon": "LONG_TERM_COMPOUNDER",
        "side": "LONG",
        "realized_vol_annual": Decimal("0.20"),
        "target_vol_annual": Decimal("0.35"),
        "macro_regime": 1,
        "crash_detected": False,
        "etb_available": True,
        "session": "RTH",
        "natr_pct": Decimal("0.015"),
        "entry_price": Decimal("135.00"),
        "equity_usd": Decimal("100000"),
        "hold_days_estimate": 5,
    }
    base.update(overrides)
    return conv.ConvictionSignalInput.model_validate(base)


def test_risk_kernel_sha256_and_hot_path_import_purity() -> None:
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    engine_path = REPO_ROOT / "src" / "tier0_sota" / "engine.py"
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
    assert not (_extract_top_level_imports(risk_path) & _FORBIDDEN_HOT_PATH_IMPORTS)
    assert not (_extract_top_level_imports(engine_path) & _FORBIDDEN_HOT_PATH_IMPORTS)


def test_conviction_signal_input_catalyst_pit_symbol_and_none_backward_compat() -> None:
    base_sig = _make_signal(symbol="NVDA")
    none_sig = _make_signal(symbol="NVDA", catalyst_factor=None)
    assert conv.resolve_two_stage_auto_leverage(none_sig) == conv.resolve_two_stage_auto_leverage(
        base_sig
    )

    # Symbol mismatch refused fail-closed
    with pytest.raises(ValueError, match="does not match signal symbol"):
        _make_signal(symbol="NVDA", catalyst_factor=_make_factor(symbol="AAPL"))

    # Catalyst lookahead refused fail-closed
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        _make_signal(
            symbol="NVDA",
            as_of_ns=PREWALL_NS - 1_000_000_000,
            sec_accepted_ns=PREWALL_NS - 2_000_000_000,
            catalyst_factor=_make_factor(
                symbol="NVDA",
                as_of_ns=PREWALL_NS,
                known_at_ns=PREWALL_NS,
            ),
        )

    # Prewall mismatch refused
    with pytest.raises(ValueError, match="prewall_enforced=False"):
        _make_signal(
            symbol="NVDA",
            enforce_prewall=True,
            catalyst_factor=_make_factor(symbol="NVDA", prewall_enforced=False),
        )

    # Post-wall signal rejected
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        _make_signal(symbol="NVDA", as_of_ns=POSTWALL_NS)

    # Safety flags still enforced
    for bad in (
        {"live_execution_enabled": True},
        {"paper_only": False},
        {"unprotected_shares_count": 1},
    ):
        with pytest.raises(ValueError):
            _make_signal(symbol="NVDA", **bad)


def test_resolve_two_stage_long_and_short_catalyst_coordination() -> None:
    # 1. Bullish LONG catalyst with cap=2.00 routes Stage 1 NVDL cleanly
    bull_cf = _make_factor(
        symbol="NVDA",
        long_incentive_score=Decimal("92.00"),
        short_incentive_score=Decimal("5.00"),
        net_directional_bias=Decimal("0.87"),
        auto_leverage_multiplier_cap=Decimal("2.00"),
    )
    res_bull = conv.resolve_two_stage_auto_leverage(
        _make_signal(symbol="NVDA", side="LONG", macro_regime=1, catalyst_factor=bull_cf)
    )
    assert res_bull.leverage_stage == "STAGE1_ETF_PROXY"
    assert res_bull.resolved_symbol == "NVDL"
    assert res_bull.leverage_factor == Decimal("2.0")
    assert res_bull.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT
    assert res_bull.unprotected_shares_count == 0

    # 2. Crash or VIX >= 30 ALWAYS overrides bullish catalyst
    res_crash = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="NVDA",
            side="LONG",
            macro_regime=1,
            crash_detected=True,
            stress_vix_level=Decimal("32.0"),
            catalyst_factor=bull_cf,
        )
    )
    assert res_crash.leverage_factor <= Decimal("1.00")
    assert res_crash.is_leveraged_or_inverse is False
    assert res_crash.delevered_by_regime_or_crash is True

    # 3. Bearish SHORT on non-ETB QQQ still routes Stage 1 inverse ETF SQQQ even with cap=1.50
    bear_qqq_cf = _make_factor(
        symbol="QQQ",
        long_incentive_score=Decimal("8.00"),
        short_incentive_score=Decimal("90.00"),
        net_directional_bias=Decimal("-0.82"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        archetype_hint="CRASH_HEDGE_INVERSE",
    )
    res_sqqq = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="QQQ",
            side="SHORT",
            macro_regime=-1,
            etb_available=False,
            entry_price=Decimal("480.00"),
            catalyst_factor=bear_qqq_cf,
        )
    )
    assert res_sqqq.leverage_stage == "STAGE1_ETF_PROXY"
    assert res_sqqq.resolved_symbol == "SQQQ"
    assert res_sqqq.effective_side == "LONG"
    assert res_sqqq.is_leveraged_or_inverse is True
    assert res_sqqq.unprotected_shares_count == 0

    # 4. Bearish SHORT ETB on non-proxy AAPL respects catalyst auto_leverage_multiplier_cap
    bear_aapl_cf = _make_factor(
        symbol="AAPL",
        long_incentive_score=Decimal("5.00"),
        short_incentive_score=Decimal("88.00"),
        net_directional_bias=Decimal("-0.83"),
        auto_leverage_multiplier_cap=Decimal("1.40"),
        trailing_tightness_mult=Decimal("1.15"),
    )
    res_aapl_short = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="AAPL",
            side="SHORT",
            macro_regime=1,
            etb_available=True,
            realized_vol_annual=Decimal("0.15"),
            target_vol_annual=Decimal("0.35"),
            entry_price=Decimal("220.00"),
            catalyst_factor=bear_aapl_cf,
        )
    )
    assert res_aapl_short.leverage_stage == "STAGE2_VOL_MARGIN"
    assert res_aapl_short.effective_side == "SHORT"
    assert res_aapl_short.leverage_factor <= Decimal("1.40")
    assert res_aapl_short.unprotected_shares_count == 0


def test_blackout_and_binary_haircut_delevering() -> None:
    blackout_cf = _make_factor(
        symbol="NVDA",
        long_incentive_score=Decimal("78.00"),
        short_incentive_score=Decimal("30.00"),
        net_directional_bias=Decimal("0.48"),
        auto_leverage_multiplier_cap=Decimal("0.75"),
        binary_event_haircut=Decimal("0.60"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.40"),
    )
    res_blk = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="NVDA",
            side="LONG",
            macro_regime=1,
            realized_vol_annual=Decimal("0.15"),
            target_vol_annual=Decimal("0.35"),
            catalyst_factor=blackout_cf,
        )
    )
    assert res_blk.leverage_stage == "UNLEVERED_DELEVERED"
    assert res_blk.is_leveraged_or_inverse is False
    assert res_blk.leverage_factor <= Decimal("0.75")
    assert res_blk.delevered_by_regime_or_crash is True
    assert res_blk.rule_612_stop_distance_pct <= rk.MAX_STOP_LOSS_PCT
    assert res_blk.unprotected_shares_count == 0

    # SHORT ETB RTH under blackout prefers Stage 2 de-levered <= 1.00x instead of 3x SQQQ
    qqq_blk_cf = _make_factor(
        symbol="QQQ",
        long_incentive_score=Decimal("10.00"),
        short_incentive_score=Decimal("80.00"),
        net_directional_bias=Decimal("-0.70"),
        auto_leverage_multiplier_cap=Decimal("0.80"),
        binary_event_haircut=Decimal("0.50"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.30"),
    )
    res_qqq_blk = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="QQQ",
            side="SHORT",
            macro_regime=1,
            etb_available=True,
            session="RTH",
            entry_price=Decimal("480.00"),
            catalyst_factor=qqq_blk_cf,
        )
    )
    assert res_qqq_blk.leverage_stage == "UNLEVERED_DELEVERED"
    assert res_qqq_blk.resolved_symbol == "QQQ"
    assert res_qqq_blk.leverage_factor <= Decimal("0.80")
    assert res_qqq_blk.delevered_by_regime_or_crash is True


def test_engine_trailing_tightness_clamps_and_monotonic_ratchet() -> None:
    assert "FDA_EP" in eng._ARCHETYPE_TRAIL_MULTS
    assert "CATALYST_BINARY_EVENT" in eng._ARCHETYPE_TRAIL_MULTS
    assert "IPO_DEBUT_MOMENTUM" in eng._ARCHETYPE_TRAIL_MULTS

    spec_base = eng.compute_non_noise_min_trail_spec(
        symbol="BIOT",
        entry_price=Decimal("50.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.04"),
        archetype="EARLY_EP_MOMENTUM_BURST",
    )
    spec_tight = eng.compute_non_noise_min_trail_spec(
        symbol="BIOT",
        entry_price=Decimal("50.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.04"),
        archetype="EARLY_EP_MOMENTUM_BURST",
        catalyst_trailing_mult=Decimal("1.50"),
    )
    assert spec_tight["catalyst_trailing_mult"] == Decimal("1.50")
    assert spec_tight["non_noise_min_trail_pct"] < spec_base["non_noise_min_trail_pct"]
    assert spec_tight["non_noise_min_trail_pct"] >= spec_tight["fee_and_spread_noise_floor"]
    assert spec_tight["non_noise_min_trail_pct"] <= rk.MAX_STOP_LOSS_PCT

    # High NATR + max catalyst tightness still clamped <= 2.00%
    spec_hi = eng.compute_non_noise_min_trail_spec(
        symbol="BIOT",
        entry_price=Decimal("100.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.08"),
        catalyst_trailing_mult=Decimal("1.50"),
    )
    assert spec_hi["non_noise_min_trail_pct"] <= rk.MAX_STOP_LOSS_PCT

    # Progressive trailing monotonic ratchet with catalyst_trailing_mult
    init_stop = rk.compute_capped_stop_price(Decimal("100.00"), "LONG")
    stop_base, tier_base, trail_base = eng.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("105.00"),
        current_stop=init_stop,
        session="RTH",
        natr_pct=Decimal("0.06"),
        initial_stop=init_stop,
    )
    stop_tight, tier_tight, trail_tight = eng.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("105.00"),
        current_stop=init_stop,
        session="RTH",
        natr_pct=Decimal("0.06"),
        initial_stop=init_stop,
        catalyst_trailing_mult=Decimal("1.50"),
    )
    assert tier_base >= 1 and tier_tight >= 1
    assert trail_tight <= trail_base <= rk.MAX_STOP_LOSS_PCT
    assert stop_tight >= stop_base > Decimal("100.00")

    # Monotonic: pullback never moves stop backwards
    stop_pullback, _, _ = eng.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("104.00"),
        current_stop=stop_tight,
        session="RTH",
        natr_pct=Decimal("0.06"),
        initial_stop=init_stop,
        catalyst_trailing_mult=Decimal("0.50"),
    )
    assert stop_pullback >= stop_tight

    with pytest.raises(ValueError, match="catalyst_trailing_mult"):
        eng.compute_non_noise_min_trail_spec(
            symbol="BIOT",
            entry_price=Decimal("50.00"),
            side="LONG",
            session="RTH",
            natr_pct=Decimal("0.02"),
            catalyst_trailing_mult=Decimal("2.00"),
        )


def test_house_money_pyramid_and_eod_regt_trim_catalyst_coordination() -> None:
    snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("300000"),
        effective_buying_power_usd=Decimal("300000"),
        regt_buying_power_usd=Decimal("200000"),
        multiplier=Decimal("4"),
    )
    pol = conv.extract_asset_margin_policy(None, symbol="BIOT", side="LONG")

    blackout_cf = _make_factor(
        symbol="BIOT",
        binary_event_haircut=Decimal("0.40"),
        event_blackout_active=True,
        auto_leverage_multiplier_cap=Decimal("0.75"),
    )
    pyr_blocked = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput(
            symbol="BIOT",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=100,
            avg_entry_price=Decimal("42.00"),
            current_price=Decimal("46.50"),
            current_stop_price=Decimal("44.00"),
            current_lock_tier=2,
            macro_regime=1,
            research_conviction_score=Decimal("88"),
            minute_of_day_et=11 * 60,
            catalyst_factor=blackout_cf,
        ),
        margin_snapshot=snap,
        asset_policy=pol,
    )
    assert pyr_blocked.allowed is False
    assert pyr_blocked.blocked_reason == "CATALYST_EVENT_BLACKOUT_OR_BINARY_VETO"

    # 15:50 ET Reg-T trim honors blackout overnight cap (<= 1.00x / 0.75x)
    trims_base = conv.plan_account_eod_regt_trims(
        positions=[
            conv.AccountRegTPositionInput(
                symbol="BIOT",
                side="LONG",
                current_qty=3000,  # $150k -> within 2.00x Reg-T without catalyst blackout
                mark_price=Decimal("50.00"),
                asset_policy=pol,
            )
        ],
        snapshot=snap,
        minute_of_day_et=15 * 60 + 50,
    )
    assert trims_base["BIOT"].trim_required is False

    trims_blk = conv.plan_account_eod_regt_trims(
        positions=[
            conv.AccountRegTPositionInput(
                symbol="BIOT",
                side="LONG",
                current_qty=3000,
                mark_price=Decimal("50.00"),
                asset_policy=pol,
            )
        ],
        snapshot=snap,
        minute_of_day_et=15 * 60 + 50,
        catalyst_factors={"BIOT": blackout_cf},
    )
    assert trims_blk["BIOT"].trim_required is True
    assert trims_blk["BIOT"].remaining_notional_usd <= Decimal("75000.00")
    assert trims_blk["BIOT"].unprotected_shares_count == 0


def test_scanner_pre_topk_multifeed_fusion_and_conviction_blend(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Without catalyst_factor: exact 4-feed 25.0 cap preserved
    base_boost, base_sum = scanner._compute_multifeed_conviction_fusion(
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
    assert base_boost == 25.0
    assert base_sum["feeds_confirming_count"] == 4

    # 2. With catalyst_factor: scheduled_catalyst_pit fuses cleanly <= 25.0
    cf_nvda = _make_factor(symbol="NVDA", long_incentive_score=Decimal("90.00"))
    cat_boost, cat_sum = scanner._compute_multifeed_conviction_fusion(
        {
            "side": "BUY",
            "darkpool_trf_ratio": 0.25,
            "catalyst_factor": cf_nvda,
        }
    )
    assert 0.0 < cat_boost <= 25.0
    assert "scheduled_catalyst_pit" in cat_sum["active_feeds"]
    assert cat_sum["scheduled_catalyst_pit"]["active"] is True

    # 3. blend_scanner_entries_with_conviction enriches signals with catalyst_factors
    blended = scanner.blend_scanner_entries_with_conviction(
        [{"symbol": "AAPL", "exchange": "NASDAQ", "score": 72.0, "last_price": 220.0}],
        [
            _make_signal(
                symbol="AAPL",
                entry_price=Decimal("220.00"),
                realized_vol_annual=Decimal("0.15"),
                target_vol_annual=Decimal("0.35"),
            )
        ],
        catalyst_factors={
            "AAPL": _make_factor(
                symbol="AAPL",
                as_of_ns=FIT_NS,
                known_at_ns=FIT_NS - 60_000_000_000,
                long_incentive_score=Decimal("85.00"),
                auto_leverage_multiplier_cap=Decimal("1.45"),
            )
        },
    )
    rank = conv.ConvictionUniverseRankV1.model_validate(blended["conviction_universe_rank"])
    assert rank.entries[0].leverage_resolution.leverage_factor <= Decimal("1.45")

    # 4. ExtremeMoverScanner.scan pre-Top-K surfaces scheduled catalyst mover
    now_utc = datetime(2026, 10, 15, 14, 30, 0, tzinfo=UTC)
    bar_t = now_utc - timedelta(minutes=2)
    bars: dict[str, list[Any]] = {}
    snaps: dict[str, Any] = {}
    syms = ["SPY", "QQQ", "SOXX", "RSP", "NVDA", "BIOT", "AAPL"]
    for idx, sym in enumerate(syms):
        px = 100.0 + idx * 10.0
        mv_pct = (
            1.5 if sym == "BIOT" else (4.0 if sym not in {"SPY", "QQQ", "SOXX", "RSP"} else 0.5)
        )
        prev_px = px / (1.0 + mv_pct / 100.0)
        bars[sym] = [
            SimpleNamespace(
                timestamp=bar_t - timedelta(minutes=m),
                open=prev_px,
                high=px * 1.002,
                low=prev_px * 0.998,
                close=px,
                volume=100_000.0,
            )
            for m in (3, 2, 1)
        ]
        snaps[sym] = SimpleNamespace(
            latest_trade=SimpleNamespace(price=px, timestamp=bar_t),
            daily_bar=SimpleNamespace(
                open=prev_px, high=px, low=prev_px, close=px, volume=500_000.0
            ),
            previous_daily_bar=SimpleNamespace(close=prev_px, volume=200_000.0),
        )

    class _ScanData:
        def get_stock_bars(self, req: Any) -> Any:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            if "Day" in str(getattr(req, "timeframe", "")):
                return SimpleNamespace(data={})
            return SimpleNamespace(data={s: bars[s] for s in syms if s in bars})

        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return {s: snaps[s] for s in syms if s in snaps}

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _ScanTrading:
        def get_all_assets(self, *args: Any, **kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    symbol=s, tradable=True, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
                )
                for s in syms
            ]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym, tradable=True, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
            )

        def get_option_contracts(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(option_contracts=[])

    scan_ns = int(now_utc.timestamp() * 1_000_000_000)
    biot_cf = _make_factor(
        symbol="BIOT",
        as_of_ns=scan_ns,
        known_at_ns=scan_ns - 60_000_000_000,
        long_incentive_score=Decimal("96.00"),
    )
    sc = scanner.ExtremeMoverScanner(
        screener_client=None,
        data_client=_ScanData(),
        trading_client=_ScanTrading(),
        pin_symbols=("BIOT", "NVDA", "AAPL"),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "univ.json",
    )
    doc = sc.scan(top_k=3, now_utc=now_utc, catalyst_factors={"BIOT": biot_cf})
    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert "BIOT" in by_sym
    assert by_sym["BIOT"]["catalyst_pre_topk_boost"] > 0.0
    assert "Catalyst(+" in by_sym["BIOT"]["ranking_reason"]
    assert by_sym["BIOT"]["multifeed_signals_summary"]["scheduled_catalyst_pit"]["active"] is True
    assert DataFeed.SIP.value == "sip"


def test_paper_farm_and_execution_guard_catalyst_roundtrip(tmp_path: pathlib.Path) -> None:
    farm, _brokers = _make_farm(tmp_path)
    as_of_ns = FIT_NS
    cf = _make_factor(
        symbol="AAPL",
        as_of_ns=as_of_ns,
        known_at_ns=as_of_ns - 60_000_000_000,
        long_incentive_score=Decimal("90.00"),
        short_incentive_score=Decimal("8.00"),
        net_directional_bias=Decimal("0.82"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        trailing_tightness_mult=Decimal("1.25"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("evt-sec-aapl-8k", "evt-macro-001"),
        citation_ids=("cit-edgar-001",),
    )

    sig = _make_signal(
        symbol="AAPL",
        as_of_ns=as_of_ns,
        sec_accepted_ns=as_of_ns - 600_000_000_000,
        entry_price=Decimal("220.00"),
        catalyst_factor=cf,
    )
    market_rows = {
        "AAPL": {
            "symbol": "AAPL",
            "last_price": Decimal("220.00"),
            "natr_pct": Decimal("0.025"),
            "spread_bps": Decimal("4.0"),
            "session": "RTH",
        }
    }
    plan = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows=market_rows,
        signal=sig,
        now_s=100.0,
    )
    assert plan is not None
    assert plan.paper_only is True
    assert plan.live_execution_enabled is False
    assert plan.catalyst_factor_applied is True
    assert plan.catalyst_event_ids == ("evt-sec-aapl-8k", "evt-macro-001")
    assert plan.catalyst_leverage_cap == Decimal("1.50")
    assert plan.catalyst_trailing_mult == Decimal("1.25")
    assert plan.min_trailing_pct <= rk.MAX_STOP_LOSS_PCT
    assert plan.auto_leverage is not None
    assert plan.auto_leverage.leverage_factor <= Decimal("1.50")

    dumped = plan.model_dump()
    assert dumped["catalyst_event_ids"] == ("evt-sec-aapl-8k", "evt-macro-001")
    rehydrated = paper_farm.PaperLaneEntryPlan.model_validate_json(plan.model_dump_json())
    assert rehydrated == plan

    # Guard & AlpacaPaperLane execution round-trip preserving 0 unprotected shares
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    sim.set_price("AAPL", Decimal("220.00"))
    lane = paper_farm.AlpacaPaperLane(
        plan.account, tmp_path / "sim_lane", sim, paper_farm.CrossLaneSymbolLock()
    )
    receipt = lane.submit_guarded_entry(
        symbol=plan.symbol,
        side=plan.side,
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin or "AUTO_ENTRY",
        client_order_id="m4-aapl-guarded",
        entry_plan=plan,
    )
    assert receipt is not None
    parent = sim.get_order_by_id(receipt["broker_order_id"])
    guard = execution.Guard(
        lane,
        "m4-aapl-guarded",
        plan.symbol,
        plan.side,
        Decimal(str(receipt["stop_price"])),
        Decimal(str(receipt["stop_price"])),
        plan.natr_pct,
        "RTH",
        False,
        parent,
        strategy_assignment=plan,
    )
    execution._sync_guard_pyramid_metadata(
        guard,
        macro_regime=1,
        row_meta={"catalyst_factor": cf.model_dump(mode="json")},
    )
    guard.fetch()
    assert guard.child is not None
    assert guard.catalyst_trailing_mult == Decimal("1.25")
    assert guard.catalyst_event_ids == ("evt-sec-aapl-8k", "evt-macro-001")
    assert Decimal(str(sim.get_open_position("AAPL").qty_available)) == Decimal("0")

    snap_dict = guard.to_position_snapshot("RTH")
    assert snap_dict["catalyst_factor_applied"] is True
    assert snap_dict["catalyst_event_ids"] == ["evt-sec-aapl-8k", "evt-macro-001"]
    assert snap_dict["catalyst_leverage_cap"] == 1.5
    assert snap_dict["catalyst_trailing_mult"] == 1.25

    # Advance price in RTH to trigger monotonic trailing ratchet
    guard.on_price(Decimal("226.00"), "RTH")
    assert guard.stop >= guard.initial

    # _paper_scanner_rows PIT enforcement on catalyst_factor
    scan_doc = {
        "generated_at_utc": datetime.fromtimestamp(as_of_ns / 1e9, tz=UTC).isoformat(),
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": "16.0"},
        "entries": [
            {
                "symbol": "AAPL",
                "last_price": 220.0,
                "catalyst_factor": cf.model_dump(mode="json"),
            }
        ],
    }
    parsed_rows = paper_farm._paper_scanner_rows(scan_doc, {})
    assert isinstance(parsed_rows["AAPL"]["catalyst_factor"], cat.PrePlannedCatalystFactorV1)

    bad_scan_doc = {
        "generated_at_utc": datetime.fromtimestamp(
            (as_of_ns - 120_000_000_000) / 1e9, tz=UTC
        ).isoformat(),
        "macro_regime": {"regime": 1, "vix_available": True},
        "entries": [
            {
                "symbol": "AAPL",
                "last_price": 220.0,
                "catalyst_factor": cf.model_dump(mode="json"),
            }
        ],
    }
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        paper_farm._paper_scanner_rows(bad_scan_doc, {})


def test_conviction_signal_input_model_copy_revalidates_pit_symbol_forbid_and_wildcard() -> None:
    sig = _make_signal(symbol="NVDA", as_of_ns=PREWALL_NS - 10_000_000_000)

    # Future catalyst_factor via model_copy must raise PIT lookahead error
    future_cf = _make_factor(
        symbol="NVDA",
        as_of_ns=PREWALL_NS,
        known_at_ns=PREWALL_NS - 1_000_000_000,
    )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        sig.model_copy(update={"catalyst_factor": future_cf})

    # Symbol mismatch via model_copy must raise ValueError
    other_cf = _make_factor(
        symbol="AAPL",
        as_of_ns=PREWALL_NS - 10_000_000_000,
        known_at_ns=PREWALL_NS - 20_000_000_000,
    )
    with pytest.raises(ValueError, match="does not match signal symbol"):
        sig.model_copy(update={"catalyst_factor": other_cf})

    # prewall_enforced=False via model_copy must raise ValueError
    non_prewall_cf = _make_factor(
        symbol="NVDA",
        as_of_ns=PREWALL_NS - 10_000_000_000,
        known_at_ns=PREWALL_NS - 20_000_000_000,
        prewall_enforced=False,
    )
    with pytest.raises(ValueError, match="prewall_enforced=False"):
        sig.model_copy(update={"catalyst_factor": non_prewall_cf})

    # extra="forbid" enforced on both model_validate and model_copy
    with pytest.raises(ValueError):
        sig.model_copy(update={"unexpected_extra_field": 123})
    with pytest.raises(ValueError):
        conv.ConvictionSignalInput.model_validate(
            {**sig.model_dump(), "unexpected_extra_field": 123}
        )

    # Wildcard catalyst symbol="*" is accepted when PIT-safe
    wildcard_cf = cat.PrePlannedCatalystFactorV1.model_construct(
        schema_version=cat.PREPLANNED_CATALYST_FACTOR_SCHEMA_VERSION,
        symbol="*",
        as_of_ns=PREWALL_NS - 10_000_000_000,
        known_at_ns=PREWALL_NS - 20_000_000_000,
        prewall_enforced=True,
        long_incentive_score=Decimal("70.00"),
        short_incentive_score=Decimal("20.00"),
        net_directional_bias=Decimal("0.50"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.10"),
        archetype_hint="MACRO_EVENT",
        active_event_ids=("evt-fomc-001",),
        citation_ids=("cit-fred-001",),
    )
    sig_wildcard = conv.ConvictionSignalInput.model_validate(
        sig.model_dump() | {"catalyst_factor": wildcard_cf}
    )
    assert sig_wildcard.catalyst_factor is not None
    assert sig_wildcard.catalyst_factor.symbol == "*"


def test_blend_and_scanner_scan_reject_pit_lookahead_symbol_mismatch_and_prewall() -> None:
    t0 = PREWALL_NS - 10_000_000_000
    older_sig = _make_signal(
        symbol="NVDA",
        as_of_ns=t0,
        sec_accepted_ns=t0 - 1_000_000_000,
        entry_price=Decimal("135.00"),
    )
    future_cf = _make_factor(
        symbol="NVDA",
        as_of_ns=PREWALL_NS,
        known_at_ns=PREWALL_NS - 1_000_000_000,
    )
    aapl_cf = _make_factor(symbol="AAPL", as_of_ns=t0, known_at_ns=t0 - 1_000_000_000)
    non_prewall_cf = _make_factor(
        symbol="NVDA",
        as_of_ns=t0,
        known_at_ns=t0 - 1_000_000_000,
        prewall_enforced=False,
    )

    with pytest.raises(ValueError, match="PIT lookahead violation"):
        scanner.blend_scanner_entries_with_conviction(
            [{"symbol": "NVDA", "exchange": "NASDAQ", "score": 70.0, "last_price": 135.0}],
            [older_sig],
            catalyst_factors={"NVDA": future_cf},
        )
    with pytest.raises(ValueError, match="does not match"):
        scanner.blend_scanner_entries_with_conviction(
            [{"symbol": "NVDA", "exchange": "NASDAQ", "score": 70.0, "last_price": 135.0}],
            [older_sig],
            catalyst_factors={"NVDA": aapl_cf},
        )
    with pytest.raises(ValueError, match="does not match"):
        scanner.blend_scanner_entries_with_conviction(
            [
                {
                    "symbol": "NVDA",
                    "exchange": "NASDAQ",
                    "score": 70.0,
                    "last_price": 135.0,
                    "catalyst_factor": aapl_cf,
                }
            ],
            [older_sig],
        )
    with pytest.raises(ValueError, match="prewall_enforced=False"):
        scanner.blend_scanner_entries_with_conviction(
            [{"symbol": "NVDA", "exchange": "NASDAQ", "score": 70.0, "last_price": 135.0}],
            [older_sig],
            catalyst_factors={"NVDA": non_prewall_cf},
        )

    # ExtremeMoverScanner.scan rejects mismatched symbol & lookahead schedule/factors
    now_utc = datetime(2026, 10, 15, 14, 30, 0, tzinfo=UTC)
    scan_ns = int(now_utc.timestamp() * 1_000_000_000)

    class _MinData:
        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

        def get_stock_snapshot(self, _req: Any) -> dict[str, Any]:
            return {}

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _MinTrading:
        def get_all_assets(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym, tradable=True, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
            )

        def get_option_contracts(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(option_contracts=[])

    sc = scanner.ExtremeMoverScanner(
        screener_client=None,
        data_client=_MinData(),
        trading_client=_MinTrading(),
        pin_symbols=("BIOT",),
        enable_sec_pit_catalysts=False,
    )
    with pytest.raises(ValueError, match="does not match key"):
        sc.scan(
            top_k=3,
            now_utc=now_utc,
            catalyst_factors={
                "BIOT": _make_factor(
                    symbol="AAPL",
                    as_of_ns=scan_ns,
                    known_at_ns=scan_ns - 60_000_000_000,
                )
            },
        )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        sc.scan(
            top_k=3,
            now_utc=now_utc,
            catalyst_factors={
                "BIOT": _make_factor(
                    symbol="BIOT",
                    as_of_ns=scan_ns + 60_000_000_000,
                    known_at_ns=scan_ns + 30_000_000_000,
                )
            },
        )

    # Valid CatalystScheduleV1 builds factors inside ExtremeMoverScanner.scan; future refused
    cit = cat.UpstreamCitationV1(
        citation_id="cit-sec-biot",
        source_name="SEC EDGAR",
        source_repo_or_api="edgartools",
        source_url="https://www.sec.gov/edgar/searchedgar/companysearch",
        spdx_license="Apache-2.0",
        pinned_ref_or_version="edgartools==5.1.0",
        retrieved_at_utc=now_utc - timedelta(minutes=5),
    )
    evt = cat.CatalystEventV1(
        event_id="evt-biot-8k",
        symbol="BIOT",
        sector="Healthcare",
        category=cat.CatalystCategory.FDA_CATALYST,
        sub_type="PDUFA_ACTION",
        title="BIOT PDUFA Action",
        scheduled_date_utc=now_utc + timedelta(days=1),
        known_at_ns=scan_ns - 120_000_000_000,
        event_window_start_utc=now_utc - timedelta(hours=1),
        event_window_end_utc=now_utc + timedelta(days=2),
        direction=cat.CatalystDirection.LONG,
        impact_score=Decimal("92.00"),
        binary_risk_flag=False,
        citation=cit,
    )
    sched_ok = cat.CatalystScheduleV1(
        as_of_ns=scan_ns,
        prewall_enforced=True,
        events=(evt,),
        citations=(cit,),
        category_counts={cat.CatalystCategory.FDA_CATALYST.value: 1},
    )
    sched_doc = sc.scan(top_k=3, now_utc=now_utc, catalyst_schedule=sched_ok)
    assert isinstance(sched_doc["entries"], list)

    sched_future = cat.CatalystScheduleV1(
        as_of_ns=scan_ns + 60_000_000_000,
        prewall_enforced=True,
        events=(evt,),
        citations=(cit,),
        category_counts={cat.CatalystCategory.FDA_CATALYST.value: 1},
    )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        sc.scan(top_k=3, now_utc=now_utc, catalyst_schedule=sched_future)


def test_resolve_lane_entry_plan_noise_tick_floors_pit_and_non_signal(
    tmp_path: pathlib.Path,
) -> None:
    farm, _ = _make_farm(tmp_path)
    t0 = FIT_NS - 10_000_000_000
    older_sig = _make_signal(
        symbol="AAPL",
        as_of_ns=t0,
        sec_accepted_ns=t0 - 1_000_000_000,
        entry_price=Decimal("10.00"),
        natr_pct=Decimal("0.005"),
    )
    future_cf = _make_factor(
        symbol="AAPL",
        as_of_ns=PREWALL_NS,
        known_at_ns=PREWALL_NS - 1_000_000_000,
    )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        paper_farm.resolve_lane_entry_plan(
            farm.lanes,
            symbol="AAPL",
            side="LONG",
            session="RTH",
            market_rows={
                "AAPL": {
                    "last_price": Decimal("10.00"),
                    "natr_pct": Decimal("0.005"),
                    "spread_bps": Decimal("50"),
                    "session": "RTH",
                }
            },
            signal=older_sig,
            catalyst_factor=future_cf,
            now_s=100.0,
        )

    # 1. Fee-and-spread noise floor respected when signal + tight catalyst_trailing_mult=1.50
    tight_cf = _make_factor(
        symbol="AAPL",
        as_of_ns=t0,
        known_at_ns=t0 - 1_000_000_000,
        auto_leverage_multiplier_cap=Decimal("1.00"),
        trailing_tightness_mult=Decimal("1.50"),
    )
    sig_noise = _make_signal(
        symbol="AAPL",
        as_of_ns=t0,
        sec_accepted_ns=t0 - 1_000_000_000,
        entry_price=Decimal("10.00"),
        natr_pct=Decimal("0.005"),
        realized_vol_annual=Decimal("0.35"),
        target_vol_annual=Decimal("0.30"),
        catalyst_factor=tight_cf,
    )
    spec_noise = eng.compute_non_noise_min_trail_spec(
        symbol="AAPL",
        side="LONG",
        entry_price=Decimal("10.00"),
        session="RTH",
        natr_pct=Decimal("0.005"),
        spread_bps=Decimal("50"),
    )
    plan_noise = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows={
            "AAPL": {
                "last_price": Decimal("10.00"),
                "natr_pct": Decimal("0.005"),
                "spread_bps": Decimal("50"),
                "session": "RTH",
            }
        },
        signal=sig_noise,
        now_s=100.0,
    )
    assert plan_noise is not None and plan_noise.auto_leverage is not None
    assert plan_noise.min_trailing_pct >= spec_noise["fee_and_spread_noise_floor"]
    assert plan_noise.stop_price == plan_noise.auto_leverage.rule_612_stop_price
    assert plan_noise.qty == plan_noise.auto_leverage.sized_shares

    # 2. Two-tick Rule-612 floor respected on $1.01 stock with trailing_tightness_mult=1.50
    sig_tick = _make_signal(
        symbol="AAPL",
        as_of_ns=t0,
        sec_accepted_ns=t0 - 1_000_000_000,
        entry_price=Decimal("1.01"),
        natr_pct=Decimal("0.01"),
        realized_vol_annual=Decimal("0.35"),
        target_vol_annual=Decimal("0.30"),
        catalyst_factor=tight_cf,
    )
    spec_tick = eng.compute_non_noise_min_trail_spec(
        symbol="AAPL",
        side="LONG",
        entry_price=Decimal("1.01"),
        session="RTH",
        natr_pct=Decimal("0.01"),
        spread_bps=Decimal("4"),
    )
    plan_tick = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows={
            "AAPL": {
                "last_price": Decimal("1.01"),
                "natr_pct": Decimal("0.01"),
                "spread_bps": Decimal("4"),
                "session": "RTH",
            }
        },
        signal=sig_tick,
        now_s=100.0,
    )
    assert plan_tick is not None and plan_tick.auto_leverage is not None
    assert plan_tick.min_trailing_pct >= spec_tick["two_tick_pct"]
    assert plan_tick.min_trailing_pct <= rk.MAX_STOP_LOSS_PCT

    # 3. Non-signal (signal=None, catalyst_factor=cf) applies tightness once & scales notional
    rows_ns = {
        "AAPL": {
            "last_price": Decimal("50.00"),
            "natr_pct": Decimal("0.04"),
            "spread_bps": Decimal("4"),
            "session": "RTH",
        }
    }
    plan_base = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows=rows_ns,
        now_s=100.0,
    )
    plan_cat_ns = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows=rows_ns,
        catalyst_factor=tight_cf,
        now_s=100.0,
    )
    blk_cf = _make_factor(
        symbol="AAPL",
        as_of_ns=t0,
        known_at_ns=t0 - 1_000_000_000,
        auto_leverage_multiplier_cap=Decimal("0.60"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.50"),
    )
    plan_blk_ns = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows=rows_ns,
        catalyst_factor=blk_cf,
        now_s=100.0,
    )
    assert plan_base is not None and plan_cat_ns is not None and plan_blk_ns is not None
    expected_spec = eng.compute_non_noise_min_trail_spec(
        symbol="AAPL",
        side="LONG",
        entry_price=plan_cat_ns.limit_price,
        session="RTH",
        natr_pct=Decimal("0.04"),
        spread_bps=Decimal("4"),
        archetype=plan_cat_ns.archetype,
        venue_profile=farm.lanes[plan_cat_ns.account].venue_profile,
        catalyst_trailing_mult=Decimal("1.50"),
    )
    assert plan_cat_ns.min_trailing_pct == expected_spec["non_noise_min_trail_pct"]
    assert plan_cat_ns.min_trailing_pct < plan_base.min_trailing_pct
    assert plan_cat_ns.catalyst_factor == tight_cf
    assert plan_blk_ns.qty < plan_cat_ns.qty


def test_delevered_by_regime_or_crash_consistency_for_proxy_and_non_proxy() -> None:
    cf_nvda = _make_factor(
        symbol="NVDA",
        binary_event_haircut=Decimal("0.50"),
        event_blackout_active=False,
        auto_leverage_multiplier_cap=Decimal("1.50"),
        long_incentive_score=Decimal("80.00"),
        short_incentive_score=Decimal("10.00"),
        net_directional_bias=Decimal("0.70"),
    )
    cf_aapl = _make_factor(
        symbol="AAPL",
        binary_event_haircut=Decimal("0.50"),
        event_blackout_active=False,
        auto_leverage_multiplier_cap=Decimal("1.50"),
        long_incentive_score=Decimal("80.00"),
        short_incentive_score=Decimal("10.00"),
        net_directional_bias=Decimal("0.70"),
    )
    res_nvda = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="NVDA",
            side="LONG",
            macro_regime=1,
            crash_detected=False,
            stress_vix_level=None,
            realized_vol_annual=Decimal("0.15"),
            target_vol_annual=Decimal("0.35"),
            catalyst_factor=cf_nvda,
        )
    )
    res_aapl = conv.resolve_two_stage_auto_leverage(
        _make_signal(
            symbol="AAPL",
            side="LONG",
            macro_regime=1,
            crash_detected=False,
            stress_vix_level=None,
            realized_vol_annual=Decimal("0.15"),
            target_vol_annual=Decimal("0.35"),
            catalyst_factor=cf_aapl,
        )
    )
    assert res_nvda.leverage_stage == "STAGE2_VOL_MARGIN"
    assert res_nvda.leverage_factor == Decimal("1.5000")
    assert res_nvda.delevered_by_regime_or_crash is False
    assert res_nvda.delever_reason is None
    assert res_aapl.leverage_stage == "STAGE2_VOL_MARGIN"
    assert res_aapl.delevered_by_regime_or_crash is False


def test_route_situations_inverse_proxy_non_signal_and_stale_rank_fresh_catalyst(
    tmp_path: pathlib.Path,
) -> None:
    farm, _ = _make_farm(tmp_path)
    t0 = FIT_NS - 20_000_000_000
    t1 = FIT_NS - 5_000_000_000

    # 1. Non-signal inverse-proxy short (QQQ SELL non-ETB -> SOXS LONG) keeps catalyst_factor
    qqq_cf = _make_factor(
        symbol="QQQ",
        as_of_ns=t1,
        known_at_ns=t1 - 1_000_000_000,
        long_incentive_score=Decimal("10.00"),
        short_incentive_score=Decimal("90.00"),
        net_directional_bias=Decimal("-0.80"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        archetype_hint="CRASH_HEDGE_INVERSE",
    )
    market_rows_inv = {
        "QQQ": {
            **MOVER_ADMISSION_EVIDENCE,
            "symbol": "QQQ",
            "side": "SELL",
            "shortable": True,
            "easy_to_borrow": False,
            "last_price": Decimal("480.00"),
            "natr_pct": Decimal("0.02"),
            "spread_bps": Decimal("4"),
            "catalyst_factor": qqq_cf,
        },
        "SOXS": {
            "symbol": "SOXS",
            "side": "BUY",
            "last_price": Decimal("12.00"),
            "natr_pct": Decimal("0.04"),
            "spread_bps": Decimal("4"),
        },
    }
    inv_plan = farm.route_situations(
        market_rows_inv["QQQ"],
        market_rows_inv,
        macro_regime=-1,
        session="RTH",
        now_s=100.0,
    )
    assert isinstance(inv_plan, paper_farm.PaperLaneEntryPlan)
    assert inv_plan.source_symbol == "QQQ"
    assert inv_plan.symbol == "SOXS"
    assert inv_plan.side == "LONG"
    assert inv_plan.catalyst_factor_applied is True
    assert inv_plan.catalyst_factor == qqq_cf
    assert inv_plan.catalyst_event_ids == qqq_cf.active_event_ids

    # 2. Stale rank signal (as_of_ns=t0) + newer scan-time catalyst_factor (t0 < known_at_ns <= t1)
    stale_sig = _make_signal(
        symbol="AAPL",
        as_of_ns=t0,
        sec_accepted_ns=t0 - 1_000_000_000,
        entry_price=Decimal("220.00"),
        catalyst_factor=None,
    )
    fresh_cf = _make_factor(
        symbol="AAPL",
        as_of_ns=t1,
        known_at_ns=t1 - 1_000_000_000,
    )
    scan_doc = {
        "generated_at_utc": datetime.fromtimestamp(t1 / 1e9, tz=UTC).isoformat(),
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": "16.0"},
        "entries": [
            {
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "AAPL",
                "side": "BUY",
                "last_price": 220.0,
                "natr_pct": 0.02,
                "extreme_mover_eligible": True,
                "catalyst_factor": fresh_cf.model_dump(mode="json"),
            }
        ],
        "conviction_universe_rank": conv.rank_conviction_universe(
            [stale_sig],
            scanner_entries=[{"symbol": "AAPL", "score": 80.0}],
            generated_at_ns=t0,
        ).model_dump(mode="json"),
    }
    parsed_rows = paper_farm._paper_scanner_rows(scan_doc, {})
    assert parsed_rows["AAPL"]["conviction_signal"].catalyst_factor is None
    stale_plan = farm.route_situations(
        parsed_rows["AAPL"],
        parsed_rows,
        macro_regime=1,
        session="RTH",
        now_s=100.0,
    )
    assert isinstance(stale_plan, paper_farm.PaperLaneEntryPlan)
    assert stale_plan.symbol == "AAPL"
    assert stale_plan.catalyst_factor_applied is False


def test_sync_guard_pyramid_metadata_rejects_mismatch_and_restore_guards_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    farm, _ = _make_farm(tmp_path)
    as_of_ns = FIT_NS
    blk_cf = _make_factor(
        symbol="AAPL",
        as_of_ns=as_of_ns,
        known_at_ns=as_of_ns - 60_000_000_000,
        auto_leverage_multiplier_cap=Decimal("0.75"),
        binary_event_haircut=Decimal("0.40"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.25"),
        active_event_ids=("evt-blk-aapl",),
    )
    sig = _make_signal(
        symbol="AAPL",
        as_of_ns=as_of_ns,
        sec_accepted_ns=as_of_ns - 600_000_000_000,
        entry_price=Decimal("220.00"),
        catalyst_factor=blk_cf,
    )
    plan = paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol="AAPL",
        side="LONG",
        session="RTH",
        market_rows={
            "AAPL": {
                "symbol": "AAPL",
                "last_price": Decimal("220.00"),
                "natr_pct": Decimal("0.025"),
                "spread_bps": Decimal("4.0"),
                "session": "RTH",
            }
        },
        signal=sig,
        now_s=100.0,
    )
    assert plan is not None and plan.catalyst_factor == blk_cf

    lane = farm.lanes[plan.account]
    lane.trading_client.etb_symbols.add("AAPL")
    rec = lane.submit_guarded_entry(
        symbol=plan.symbol,
        side=plan.side,
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin or "AUTO_ENTRY",
        client_order_id="m4-restore-aapl",
        entry_plan=plan,
    )
    assert rec is not None

    # Symbol mismatch refused fail-closed in _sync_guard_pyramid_metadata
    cold_guards = execution.restore_guards(farm, {plan.account: {}})
    restored_cold = cold_guards["AAPL"]
    assert restored_cold.catalyst_factor == blk_cf
    assert restored_cold.catalyst_trailing_mult == Decimal("1.25")
    assert restored_cold.catalyst_event_ids == ("evt-blk-aapl",)

    with pytest.raises(ValueError, match="does not match guard symbol"):
        execution._sync_guard_pyramid_metadata(
            restored_cold,
            macro_regime=1,
            row_meta={
                "catalyst_factor": _make_factor(
                    symbol="NVDA", as_of_ns=as_of_ns, known_at_ns=as_of_ns - 60_000_000_000
                )
            },
        )

    # Warm restore_guards + _merge_guard_runtime_state preserves catalyst_factor
    warm_guards = execution.restore_guards(farm, {plan.account: {}}, existing_guards=cold_guards)
    restored_warm = warm_guards["AAPL"]
    assert restored_warm.catalyst_factor == blk_cf

    fresh_no_cf = execution.Guard(
        lane,
        restored_warm.client_id,
        "AAPL",
        "LONG",
        restored_warm.initial,
        restored_warm.stop,
        restored_warm.natr,
        "RTH",
        False,
        restored_warm.parent,
    )
    merged = execution._merge_guard_runtime_state(fresh_no_cf, restored_warm)
    assert merged.catalyst_factor == blk_cf
    assert merged.catalyst_trailing_mult == Decimal("1.25")
    assert merged.catalyst_event_ids == ("evt-blk-aapl",)

    # EOD Reg-T trim honors restored guard's 0.75x catalyst cap
    pol = conv.extract_asset_margin_policy(None, symbol="AAPL", side="LONG")
    snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("300000"),
        effective_buying_power_usd=Decimal("300000"),
        regt_buying_power_usd=Decimal("200000"),
        multiplier=Decimal("4"),
    )
    trims = conv.plan_account_eod_regt_trims(
        positions=[
            conv.AccountRegTPositionInput(
                symbol="AAPL",
                side="LONG",
                current_qty=600,
                mark_price=Decimal("220.00"),
                asset_policy=pol,
            )
        ],
        snapshot=snap,
        minute_of_day_et=15 * 60 + 50,
        catalyst_factors={"AAPL": restored_cold.catalyst_factor},
    )
    assert trims["AAPL"].trim_required is True
    assert trims["AAPL"].remaining_notional_usd <= Decimal("75000.00")


def test_house_money_pyramid_allowed_tightness_and_engine_half_mult_calibrated() -> None:
    snap = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("300000"),
        effective_buying_power_usd=Decimal("300000"),
        regt_buying_power_usd=Decimal("200000"),
        multiplier=Decimal("4"),
    )
    pol = conv.extract_asset_margin_policy(None, symbol="NVDA", side="LONG")
    base_req: dict[str, Any] = {
        "symbol": "NVDA",
        "side": "LONG",
        "session": "RTH",
        "equity_usd": Decimal("100000"),
        "start_equity_usd": Decimal("100000"),
        "existing_qty": 100,
        "avg_entry_price": Decimal("100.00"),
        "current_price": Decimal("106.00"),
        "current_stop_price": Decimal("102.00"),
        "current_lock_tier": 2,
        "macro_regime": 1,
        "research_conviction_score": Decimal("88"),
        "realized_vol_annual": Decimal("0.20"),
        "target_vol_annual": Decimal("0.35"),
        "natr_pct": Decimal("0.04"),
        "spread_bps": Decimal("4"),
        "minute_of_day_et": 11 * 60,
    }
    allowed_cf_neutral = _make_factor(
        symbol="NVDA",
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        auto_leverage_multiplier_cap=Decimal("1.50"),
        trailing_tightness_mult=Decimal("1.00"),
    )
    allowed_cf_tight = _make_factor(
        symbol="NVDA",
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        auto_leverage_multiplier_cap=Decimal("1.50"),
        trailing_tightness_mult=Decimal("1.40"),
    )
    pyr_neutral = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput.model_validate(
            {**base_req, "catalyst_factor": allowed_cf_neutral}
        ),
        margin_snapshot=snap,
        asset_policy=pol,
    )
    pyr_tight = conv.evaluate_house_money_pyramid_tranche(
        conv.HouseMoneyPyramidInput.model_validate(
            {**base_req, "catalyst_factor": allowed_cf_tight}
        ),
        margin_snapshot=snap,
        asset_policy=pol,
    )
    assert pyr_neutral.allowed is True and pyr_tight.allowed is True
    assert pyr_tight.tranche_stop_price is not None
    assert pyr_neutral.tranche_stop_price is not None
    assert pyr_tight.tranche_stop_price > pyr_neutral.tranche_stop_price

    # engine.py catalyst_trailing_mult=0.50 with calibrated_min_trailing_pct widens safely <= 2.00%
    cal_wide = eng.compute_non_noise_min_trail_spec(
        symbol="NVDA",
        entry_price=Decimal("100.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.02"),
        calibrated_min_trailing_pct=Decimal("0.0050"),
        catalyst_trailing_mult=Decimal("0.50"),
    )
    assert cal_wide["non_noise_min_trail_pct"] == Decimal("0.010000")
    assert cal_wide["non_noise_min_trail_pct"] <= rk.MAX_STOP_LOSS_PCT

    cal_clamped = eng.compute_non_noise_min_trail_spec(
        symbol="NVDA",
        entry_price=Decimal("100.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.02"),
        calibrated_min_trailing_pct=Decimal("0.0150"),
        catalyst_trailing_mult=Decimal("0.50"),
    )
    assert cal_clamped["non_noise_min_trail_pct"] == rk.MAX_STOP_LOSS_PCT
