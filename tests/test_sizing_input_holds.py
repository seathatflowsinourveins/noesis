"""ADR-0046 admission receipts. All venue clients are in-process simulators."""

import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.test_live_runner_modes import _paper_farm
from tests.test_live_tiers import _live_farm, _live_sim, _scan_with_one_mover

from tier0_sota.live import execution, runner
from tier0_sota.live import paper_farm as pf
from tier0_sota.live.compounding_feedback import COMPOUNDING_FEEDBACK_MANIFEST_FILENAME


def test_paper_lane_order_stream(tmp_path: Path) -> None:
    farm, sims = _paper_farm(tmp_path)
    entries = []
    symbols = ("NVDA", "MSFT", "AMD")
    archetypes = ("EARLY_EP_MOMENTUM_BURST", "VCP_BREAKOUT", "EXHAUSTION_HAMMER")
    for symbol, archetype in zip(symbols, archetypes, strict=True):
        entry = _scan_with_one_mover("RTH", "LONG")[0]["entries"][0]
        entries.append(entry | {"symbol": symbol, "archetype": archetype})
        for sim in sims.values():
            sim.set_price(symbol, "100.00")
    farm.dispatch_movers(entries, macro_regime=1, session="RTH")
    for idx, symbol in enumerate(symbols, start=1):
        (call,) = sims[f"ALPACA_PA{idx}"].calls("submit_order")
        assert {k: v for k, v in call.payload.items() if k != "client_order_id"} == {
            "symbol": symbol,
            "qty": 500,
            "side": "buy",
            "type": "limit",
            "time_in_force": "gtc",
            "order_class": "oto",
            "extended_hours": False,
            "stop_loss": {"stop_price": 98.55},
            "limit_price": 100.05,
        }


def test_one_bad_row_holds_only_itself(tmp_path: Path) -> None:
    farm, sims = _paper_farm(tmp_path)
    good = _scan_with_one_mover("RTH", "LONG")[0]["entries"][0]
    bad = good | {"symbol": "AMD", "conviction_signal": {"entry_price": "invalid"}}
    assert farm.route_situations(bad, {}, session="RTH", macro_regime=1) == pf.RouteHold(
        "HOLD_INVALID_ROW"
    )
    for sim in sims.values():
        sim.set_price("NVDA", "100")
    farm.dispatch_movers([bad, good], macro_regime=1, session="RTH")
    assert [c.payload["symbol"] for sim in sims.values() for c in sim.calls("submit_order")] == [
        "NVDA"
    ]


def _sizing(environment="LIVE", open_notional="0", dynamic=True, **fields):
    return pf.resolve_dynamic_confidence_sizing(
        {
            "admitted": True,
            "confidence_tier": "DECISIVE_TIER_S",
            "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
            "decisive_confidence_score": 90,
            **fields,
        },
        environment=environment,
        equity=Decimal("10000"),
        lane_profile={},
        current_open_notional_usd=Decimal(open_notional),
        env={
            "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": str(dynamic).lower(),
            "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT": "0.60",
            "TIER0_LIVE_MICRO_1SHARE_ENABLED": "true",
        },
    )


@pytest.mark.parametrize("environment", ["PAPER", "LIVE"])
@pytest.mark.parametrize("multiplier", ["0", "0.000001"])
def test_zero_multiplier_holds(environment, multiplier):
    result = _sizing(environment, compounding_notional_multiplier=multiplier)
    assert not result["admitted"] and result["qty_cap"] == 0 and not result["force_qty_one"]
    assert result["max_notional_pct"] == 0 and result["disarm_reasons"] == [
        "FEEDBACK_NOTIONAL_ZERO"
    ]


@pytest.mark.parametrize("dynamic", [True, False])
def test_portfolio_cap_after_step_down(dynamic):
    result = _sizing(open_notional="5995", dynamic=dynamic, compounding_notional_multiplier="0.5")
    assert result["admitted"] and result["max_notional_pct"] == Decimal("0.0005")
    assert result["recommended_cash_alloc_pct"] == result["max_notional_pct"]
    assert not _sizing(open_notional="6000", dynamic=dynamic)["admitted"]


@pytest.mark.parametrize("label", [None, "", "  "])
def test_legacy_fallback_takes_unmapped_cap(label):
    result = _sizing(**({} if label is None else {"historical_edge_tier": label}))
    assert result["max_notional_pct"] == Decimal("0.06")
    assert result["risk_per_trade_pct"] == Decimal("0.0030")
    assert _sizing(historical_edge_tier="PROVEN_POSITIVE_EDGE")["max_notional_pct"] > Decimal(
        "0.06"
    )


def test_corrupt_policy_holds_micro_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    _, lane = _live_farm(tmp_path, sim)
    lane.equity_verified_at = time.time()
    (tmp_path / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text("{", encoding="utf-8")
    monkeypatch.setattr(pf, "is_live_micro_1share_enabled", lambda: True)
    assert (
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            session="RTH",
            ref_price=Decimal("100"),
            origin="OWNER_1SHARE_MICRO_LIVE_EARLY_EP",
            entry_authority="OPERATOR_CONFIRMED",
            max_qty=1,
        )
        is None
    )
    assert sim.mutating_call_count == 0


def test_corrupt_policy_holds_pyramid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    farm, sims = _paper_farm(tmp_path)
    now = datetime(2026, 11, 30, 15, 30, tzinfo=UTC)
    runner.refresh_accounts(farm, now, "RTH", publish=False)
    lane = farm.lanes["ALPACA_PA2"]
    guard = execution.Guard(
        lane=lane,
        client_id="pyramid",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("24"),
        stop=Decimal("25.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        lock_tier=1,
        parent=SimpleNamespace(
            id="parent",
            filled_qty="10",
            status=SimpleNamespace(value="filled"),
            filled_avg_price="25.00",
            legs=[],
        ),
    )
    # Refusal remains authoritative even if a producer reports no usable policy.
    monkeypatch.setattr(
        execution,
        "evaluate_symbol_feedback_gate",
        lambda *args, **kwargs: {"allowed": False, "policy_present": False},
    )
    result = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=now,
        quote_price=Decimal("26"),
        macro_regime=1,
        conviction_score=Decimal("80"),
        realized_vol_annual=Decimal("0.20"),
        target_vol_annual=Decimal("0.30"),
    )
    assert not result["allowed"] and result["reason"] == "COMPOUNDING_BLEED_QUARANTINE"
    assert sims[lane.account].mutating_call_count == 0
