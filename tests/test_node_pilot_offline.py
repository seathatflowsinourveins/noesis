from __future__ import annotations

import asyncio
import configparser
import json
import re
import shlex
import shutil
import subprocess
import threading
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest
from nautilus_trader import model as nm
from nautilus_trader.adapters.sandbox import (
    SandboxExecutionClientConfig,
    SandboxExecutionClientFactory,
)
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import Environment
from nautilus_trader.live import InstrumentProvider, LiveNodeBuilder, NodeState

from tier0_sota.live import node_data
from tier0_sota.live.node_data import RecordedBarClient, RecordedFeed
from tier0_sota.live.node_pilot import (
    backtest_reference,
    build_sandbox_pilot_node,
    run_sandbox,
    write_session,
)
from tier0_sota.provenance import compute_canonical_sha256


def test_expected_trace_nonempty_and_equal() -> None:
    feed = RecordedFeed.load()
    expected = backtest_reference(feed)
    actual = asyncio.run(run_sandbox(feed))
    assert (
        expected
        == actual["fills"]
        == [
            {
                "side": "BUY",
                "quantity": "1",
                "order_type": "MARKET",
                "stop_price": None,
                "fill_price": "336.07",
            },
            {
                "side": "SELL",
                "quantity": "1",
                "order_type": "STOP_MARKET",
                "stop_price": "335.28",
                "fill_price": "335.28",
            },
        ]
    )


def test_only_simulated_exec_client() -> None:
    registrations = []
    add = LiveNodeBuilder.add_simulated_exec_client

    def register(builder, name, factory, config):
        registrations.append((name, type(factory), type(config)))
        return add(builder, name, factory, config)

    with (
        patch.object(LiveNodeBuilder, "add_simulated_exec_client", register),
        patch.object(
            LiveNodeBuilder,
            "add_exec_client",
            side_effect=AssertionError("external execution client"),
        ),
    ):
        node = build_sandbox_pilot_node(RecordedFeed.load())
        try:
            assert node.environment == Environment.SANDBOX
            assert registrations == [
                ("XNAS", SandboxExecutionClientFactory, SandboxExecutionClientConfig)
            ]
        finally:
            node.dispose()


def test_venue_settings_match() -> None:
    feed = RecordedFeed.load()
    args_seen = []
    add = BacktestEngine.add_venue

    def register(engine, venue, oms_type, account_type, starting_balances, **kwargs):
        args_seen.append((str(oms_type), str(account_type), kwargs.copy()))
        return add(engine, venue, oms_type, account_type, starting_balances, **kwargs)

    with patch.object(BacktestEngine, "add_venue", register):
        backtest_reference(feed)
    ((oms, account, kwargs),) = args_seen
    actual = asyncio.run(run_sandbox(feed))["client_settings"]
    assert actual["use_reduce_only"] is kwargs["use_reduce_only"] is False
    assert actual["support_contingent_orders"] is kwargs["support_contingent_orders"] is True
    assert actual["oms_type"] == oms == "NETTING"
    assert actual["account_type"] == account == "MARGIN"
    assert actual["fee_model"] == str(kwargs["fee_model"])
    assert "MakerTakerFeeModel" in actual["fee_model"]
    assert "maker: 0.0004, taker: 0.0004" in actual["fee_model"]


def test_deterministic_instrument_and_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    feed = RecordedFeed.load()
    ticks = []
    publish = RecordedBarClient._handle_data

    def record(client, bar):
        provider = client.instrument_provider
        assert isinstance(provider, InstrumentProvider) and provider.count == 1
        instrument = provider.find(feed.instrument.id)
        assert isinstance(instrument, nm.Equity) and instrument == feed.instrument
        ticks.append((client.feed_clock.timestamp_ns(), bar.ts_event))
        publish(client, bar)

    with patch.object(RecordedBarClient, "_handle_data", record):
        asyncio.run(run_sandbox(feed))
    assert ticks == [(t, t) for t in [1791207300000000000, 1791207360000000000]]
    monkeypatch.setattr(
        node_data, "RECORDED_BARS", node_data.RECORDED_BARS.replace(b"335.28", b"334.28")
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        RecordedFeed.load()


def test_terminates_and_disconnects() -> None:
    disconnected = []
    disconnect = RecordedBarClient._disconnect

    async def observe(client):
        await disconnect(client)
        disconnected.append(client)

    async def run():
        node = build_sandbox_pilot_node(RecordedFeed.load())
        handle = node.handle()
        original_tasks = asyncio.all_tasks()
        try:
            async with asyncio.timeout(10):
                await node.run_async()
            assert handle.state == NodeState.STOPPED
            assert asyncio.all_tasks() == original_tasks
        finally:
            node.dispose()

    threads = set(threading.enumerate())
    with patch.object(RecordedBarClient, "_disconnect", observe):
        asyncio.run(run())
    (client,) = disconnected
    assert client.is_connected is False
    assert set(threading.enumerate()) - threads == set()


def test_receipt_schema_v1_fields_present(tmp_path: Path) -> None:
    paths = [write_session(tmp_path) for _ in range(2)]
    assert set(paths) == set(tmp_path.iterdir())
    assert len(set(paths)) == 2
    for path in paths:
        receipt = json.loads(path.read_bytes())
        assert receipt["schema_version"] == "tier0.node-pilot-receipt.v1"
        assert receipt["sandbox_only"] is True and receipt["live_activation_evidence"] is False
        assert str(UUID(receipt["run_id"])) == path.stem
        assert receipt["trading_date"] == "2026-10-05"
        assert (
            receipt["feed_digest"]
            == "ecfeef4208f70e16bd476a073d526c4b705ef3d481553ea4e2189d9254ce09bc"
        )
        chronology = receipt["price_chronology"]
        stamps = [1791207300000000000, 1791207360000000000]
        assert chronology == {
            "timestamps_ns": stamps,
            "first_ts_ns": stamps[0],
            "last_ts_ns": stamps[-1],
            "timestamps_sha256": compute_canonical_sha256(stamps),
            "strictly_increasing": True,
        }
        assert receipt["client_settings_digest"] == compute_canonical_sha256(
            receipt["client_settings"]
        )
        assert receipt["expected_fills"] == receipt["actual_fills"]
        transitions = receipt["actual_protective_transitions"]
        assert [t["event"] for t in transitions] == [
            "OrderInitialized",
            "OrderSubmitted",
            "OrderAccepted",
            "OrderFilled",
        ]
        assert len({t["order_id"] for t in transitions}) == 1
        (interval,) = receipt["measured_position_intervals"]
        assert {t["position_id"] for t in transitions} == {interval["position_id"]}
        assert interval["quantity"] == "1"
        assert (
            interval["opened_ns"] <= interval["stop_accepted_ns"] == transitions[2]["ts_event_ns"]
        )
        assert (
            interval["stop_accepted_ns"] <= interval["closed_ns"] == transitions[-1]["ts_event_ns"]
        )
        assert interval["opened_ns"] < interval["closed_ns"]


def test_schedule_unit_pair_or_scheduler_committed() -> None:
    root = Path(__file__).resolve().parents[1]
    units = root / "docker/systemd"
    service_name = "tier0-node-pilot-sandbox.service"
    service = configparser.ConfigParser(strict=False, interpolation=None)
    service.read_string((units / service_name).read_text())
    timer = configparser.ConfigParser(interpolation=None)
    timer.read_string((units / "tier0-node-pilot-sandbox.timer").read_text())
    assert timer["Timer"]["Unit"] == service_name
    assert timer["Timer"]["OnCalendar"] == "Mon..Fri *-*-* 16:10:00 America/New_York"
    assert timer["Install"]["WantedBy"] == "timers.target"
    assert service["Service"]["Type"] == "oneshot"
    assert service["Service"]["PrivateNetwork"] == "yes"
    shell, flag, command = shlex.split(service["Service"]["ExecStart"])
    assert (shell, flag) == ("/bin/bash", "-c")
    path_export, run = command.split(" && ")
    assert path_export.startswith('export PATH="$HOME/.local/share/mise/shims:')
    assert shlex.split(run) == ["exec", "just", "node-pilot-session"]
    unit_text = (units / service_name).read_text().lower()
    assert not re.search(
        r"environmentfile|loadcredential|alpaca|ibkr|fnox|broker|supervisor|live", unit_text
    )
    just = shutil.which("just")
    assert just
    recipe = subprocess.run(
        [just, "--show", "node-pilot-session"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    assert "python -m tier0_sota.live.node_pilot" in recipe
    assert not re.search(r"fnox|alpaca|ibkr|runner|supervisor", recipe)
