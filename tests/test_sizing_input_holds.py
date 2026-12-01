"""ADR-0046 admission receipts. All venue clients are in-process simulators."""

from pathlib import Path

from tests.test_live_runner_modes import _paper_farm
from tests.test_live_tiers import _scan_with_one_mover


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
