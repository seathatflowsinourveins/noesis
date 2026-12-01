"""Run the recorded entry and protective stop on a backtest and an offline sandbox node."""

from __future__ import annotations

import argparse
import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from nautilus_trader import model as nm
from nautilus_trader.adapters.sandbox import (
    SandboxExecutionClientConfig,
    SandboxExecutionClientFactory,
)
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import Cache, Environment, LoggerConfig, LogLevel
from nautilus_trader.live import LiveNode, NodeState
from nautilus_trader.trading import Strategy

from tier0_sota.engine import build_sota_venue_config
from tier0_sota.live.compounding_feedback import atomic_write_json
from tier0_sota.live.node_data import RecordedBarFactory, RecordedFeed, ReplayConfig
from tier0_sota.provenance import compute_canonical_sha256

DEFAULT_RECEIPT_DIR = Path("/mnt/z/sota-data/manifests/node_pilot")
_LOGGING = LoggerConfig(stdout_level=LogLevel.ERROR)
_DATA_ID = nm.ClientId("RECORDED")


def _sandbox_settings() -> SandboxExecutionClientConfig:
    # Four bps per side is engine.build_sandbox_live_node's maker/taker schedule.
    venue = build_sota_venue_config(cost_bps_per_side=Decimal("4"))
    return SandboxExecutionClientConfig(
        venue=nm.Venue(venue.name),
        starting_balances=[nm.Money.from_str(x) for x in venue.starting_balances],
        base_currency=venue.base_currency,
        oms_type=venue.oms_type,
        account_type=venue.account_type,
        fee_model=venue.fee_model,
        support_contingent_orders=venue.support_contingent_orders,
        use_reduce_only=venue.use_reduce_only,
    )


def client_settings(config: SandboxExecutionClientConfig) -> dict[str, object]:
    return {
        "venue": str(config.venue),
        "oms_type": str(config.oms_type),
        "account_type": str(config.account_type),
        "use_reduce_only": config.use_reduce_only,
        "support_contingent_orders": config.support_contingent_orders,
        "base_currency": str(config.base_currency),
        "starting_balances": [str(money) for money in config.starting_balances],
        "fee_model": str(config.fee_model),
    }


class PilotStrategy(Strategy):
    """Buy the recorded up bar, protect at its low and exit on the crossing."""

    def __init__(self, config: RecordedFeed | ReplayConfig) -> None:
        super().__init__()
        self.feed = config.feed if isinstance(config, ReplayConfig) else config
        self.replay = config if isinstance(config, ReplayConfig) else None
        self.stop_id: nm.ClientOrderId | None = None

    def on_start(self) -> None:
        self.subscribe_bars(self.feed.bar_type)

    def on_bar(self, bar: nm.Bar) -> None:
        if bar.ts_event == self.feed.bars[0].ts_event and bar.close.raw > bar.open.raw:
            self.submit_order(
                self.order_factory.market(
                    self.feed.instrument.id, nm.OrderSide.BUY, nm.Quantity.from_int(1)
                )
            )

    def on_position_opened(self, event: nm.PositionOpened) -> None:
        order = self.order_factory.stop_market(
            event.instrument_id,
            nm.OrderSide.SELL,
            event.quantity,
            self.feed.bars[0].low,
            trigger_type=nm.TriggerType.LAST_PRICE,
        )
        self.stop_id = order.client_order_id
        self.submit_order(order)

    def on_order_accepted(self, event: nm.OrderAccepted) -> None:
        if self.replay is not None and event.client_order_id == self.stop_id:
            self.replay.stop_accepted.set()

    def on_position_closed(self, event: nm.PositionClosed) -> None:
        if self.replay is not None:
            self.shutdown_system("Recorded position closed")


def build_sandbox_pilot_node(
    data_cfg: RecordedFeed,
    *,
    settings: SandboxExecutionClientConfig | None = None,
) -> LiveNode:
    replay = ReplayConfig(feed=data_cfg)
    settings = settings or _sandbox_settings()
    node = (
        LiveNode.builder("node-pilot", nm.TraderId("PILOT-001"), Environment.SANDBOX)
        .with_logging(_LOGGING)
        .with_reconciliation(False)
        .with_timeout_connection(3)
        .with_timeout_portfolio(3)
        .with_timeout_disconnection_secs(2)
        .with_delay_post_stop_secs(0)
        .with_delay_shutdown_secs(0)
        .add_data_client(str(_DATA_ID), RecordedBarFactory, replay)
        .add_simulated_exec_client(str(settings.venue), SandboxExecutionClientFactory(), settings)
        .build()
    )
    node.add_strategy(PilotStrategy(replay))
    return node


def _trace(cache: Cache) -> dict[str, Any]:
    positions = cache.positions()
    if len(positions) != 1 or not positions[0].is_closed:
        raise ValueError(f"Expected one complete recorded position, got {positions}")
    position = positions[0]
    fills = []
    transitions = []
    for event in position.events():
        order = cache.order(event.client_order_id)
        if order is None:
            raise ValueError(f"Missing cached order for fill {event.trade_id}")
        stop = getattr(order, "trigger_price", None)
        fills.append(
            {
                "side": str(event.order_side),
                "quantity": str(event.last_qty),
                "order_type": str(event.order_type),
                "stop_price": str(stop) if stop else None,
                "fill_price": str(event.last_px),
            }
        )
        if stop:
            transitions.extend(
                {
                    "position_id": str(position.id),
                    "order_id": str(event.client_order_id),
                    "event": type(change).__name__,
                    "ts_event_ns": change.ts_event,
                    "stop_price": str(stop),
                    "quantity": str(order.quantity),
                }
                for change in order.events()
            )
    if [f["side"] for f in fills] != ["BUY", "SELL"] or len(cache.orders()) != len(fills):
        raise ValueError("Expected exactly the recorded entry and protective exit")
    accepted = [t["ts_event_ns"] for t in transitions if t["event"] == "OrderAccepted"]
    if len(accepted) != 1 or not position.ts_opened <= accepted[0] <= position.ts_closed:
        raise ValueError("Missing or out-of-sequence protective acceptance")
    return {
        "fills": fills,
        "protective_transitions": transitions,
        "position_intervals": [
            {
                "position_id": str(position.id),
                "opened_ns": position.ts_opened,
                "closed_ns": position.ts_closed,
                "quantity": str(position.peak_qty),
                "stop_accepted_ns": accepted[0],
            }
        ],
    }


def backtest_reference(feed: RecordedFeed) -> list[dict[str, Any]]:
    config = build_sota_venue_config(cost_bps_per_side=Decimal("4"))
    engine = BacktestEngine(BacktestEngineConfig(logging=_LOGGING, run_analysis=False))
    try:
        engine.add_venue(
            nm.Venue(config.name),
            config.oms_type,
            config.account_type,
            [nm.Money.from_str(s) for s in config.starting_balances],
            base_currency=config.base_currency,
            fee_model=config.fee_model,
            use_reduce_only=config.use_reduce_only,
            support_contingent_orders=config.support_contingent_orders,
        )
        engine.add_instrument(feed.instrument)
        engine.add_data(feed.bars, client_id=_DATA_ID)
        engine.add_strategy(PilotStrategy(feed))
        engine.run()
        return _trace(engine.cache)["fills"]
    finally:
        engine.dispose()


async def run_sandbox(feed: RecordedFeed) -> dict[str, Any]:
    settings = _sandbox_settings()
    node = build_sandbox_pilot_node(feed, settings=settings)
    cache, handle = node.cache, node.handle()
    try:
        async with asyncio.timeout(12):
            await node.run_async()
        if handle.state != NodeState.STOPPED:
            raise RuntimeError(f"Sandbox stopped in {handle.state}")
        observed = cache.bars(feed.bar_type) or []  # Nautilus cache is newest first.
        if tuple(reversed(observed)) != feed.bars:
            raise ValueError("Sandbox bar history differs from the pinned feed")
        return {**_trace(cache), "client_settings": client_settings(settings)}
    finally:
        node.dispose()


def write_session(receipt_dir: Path = DEFAULT_RECEIPT_DIR) -> Path:
    feed = RecordedFeed.load()
    expected = backtest_reference(feed)
    actual = asyncio.run(run_sandbox(feed))
    if expected != actual["fills"]:
        raise ValueError(f"Sandbox fills {actual['fills']} differ from reference {expected}")
    settings = actual["client_settings"]
    run_id = str(uuid4())
    path = receipt_dir / f"{run_id}.json"
    atomic_write_json(
        path,
        {
            "schema_version": "tier0.node-pilot-receipt.v1",
            "sandbox_only": True,
            "live_activation_evidence": False,
            "run_id": run_id,
            "trading_date": feed.trading_date,
            "feed_digest": feed.digest,
            "price_chronology": feed.price_chronology,
            "client_settings": settings,
            "client_settings_digest": compute_canonical_sha256(settings),
            "expected_fills": expected,
            "actual_fills": actual["fills"],
            "actual_protective_transitions": actual["protective_transitions"],
            "measured_position_intervals": actual["position_intervals"],
        },
        allow_nan=False,
        fsync=True,
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-dir", type=Path, default=DEFAULT_RECEIPT_DIR)
    print(write_session(parser.parse_args().receipt_dir))
