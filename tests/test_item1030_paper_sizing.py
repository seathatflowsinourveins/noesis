"""Synthetic broker reads only. No gateway, broker credentials or existing ledger."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tier0_sota.live import paper_farm as pf
from tier0_sota.live import runner

D = Decimal
NOW = datetime(2026, 9, 1, 15, tzinfo=UTC)


class Broker(pf._K4MockPaperAlpacaClient):
    def __init__(self, alias: str, equity: int) -> None:
        super().__init__(account=alias)
        self.snapshot = SimpleNamespace(
            id=f"synthetic-{alias}",
            equity=str(equity),
            last_equity="100000",
            status="ACTIVE",
            trading_blocked=False,
            account_blocked=False,
        )

    def get_account(self) -> Any:
        return self.snapshot


@pytest.fixture
def farm(tmp_path: Path) -> pf.PaperFarmCoordinator:
    clients = {
        alias: Broker(alias, value)
        for alias, value in zip(pf.ALPACA_LANE_PROFILES, (85000, 100000, 115000), strict=True)
    }
    return pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)


def _plan(lane: pf.AlpacaPaperLane, at: datetime) -> pf.PaperLaneEntryPlan:
    plan = pf.resolve_lane_entry_plan(
        {lane.account: lane},
        symbol="SYN",
        side="LONG",
        session="RTH",
        market_rows={"SYN": {"last_price": 100}},
        manifest_dir=lane.manifest_dir,
        now_s=at.timestamp(),
    )
    assert plan is not None
    return plan


def test_deferred_refresh_retains_original_observation(farm: pf.PaperFarmCoordinator) -> None:
    before = datetime.now(UTC)
    runner.refresh_accounts(
        farm, before - timedelta(hours=1), "RTH", publish=False, record_fuse=False
    )
    for lane in farm.lanes.values():
        expected = D(lane.trading_client.snapshot.equity)
        lane.trading_client.snapshot.equity = "50000"
        assert lane.start_equity == expected
        assert lane.broker_equity_synced_at_utc is not None
        assert datetime.fromisoformat(lane.broker_equity_synced_at_utc) >= before
        plan = _plan(lane, before + timedelta(hours=1))
        assert plan.sizing["equity_freshness_status"] == "STALE_RETAINED_BROKER_EQUITY"
        assert D(plan.sizing["sizing_equity_usd"]) == expected
        assert plan.sizing["equity_lane"] == lane.account


def test_fill_sync_replaces_start_equity(farm: pf.PaperFarmCoordinator) -> None:
    for lane in farm.lanes.values():
        for net in ("85000", "115000"):
            lane.trading_client.snapshot.equity = net
            result = lane.sync_broker_fills_and_status(publish_status=False)
            assert result["equity"] == float(net)
            assert lane.start_equity == D(net)
            plan = _plan(lane, datetime.now(UTC))
            assert D(plan.sizing["sizing_equity_usd"]) == D(net)
            assert plan.sizing["equity_freshness_status"] == "FRESH_BROKER_OBSERVED"


def _probe(adapter: pf.IbkrPaperAdapter, at: datetime) -> None:
    runner._persist_ibkr_health_status(
        adapter,
        gateway_ready=True,
        tcp_reachable=True,
        equity=50000.0,
        account_id="DUSYNTH",
        probe_checked_at_utc=at.isoformat(),
    )


def test_cached_probe_is_not_a_new_balance(tmp_path: Path) -> None:
    adapter = pf.IbkrPaperAdapter(tmp_path)
    now = datetime.now(UTC)
    _probe(adapter, now - timedelta(seconds=400))
    assert runner._try_reuse_ibkr_health_status(adapter, now=now) is True
    assert adapter.is_gateway_ready(now_utc=now)
    assert adapter.verified_equity(now_utc=now) is None


def test_offline_plan_uses_available_probe(tmp_path: Path) -> None:
    adapter = pf.IbkrPaperAdapter(tmp_path)
    _probe(adapter, datetime.now(UTC))
    plan = adapter.plan_guarded_order(symbol="SYN", side="LONG", ref_price=D(100))
    assert plan is not None
    assert plan["qty"] == pf.rk.size_position_by_risk(
        equity=D(50000),
        entry_price=D(str(plan["limit_price"])),
        stop_price=D(str(plan["stop_price"])),
    )
    assert plan["equity_freshness_status"] == "FRESH_BROKER_OBSERVED"


def test_unverified_submission_is_tagged_and_still_permitted(tmp_path: Path) -> None:
    submitter = Mock(include_early_supported=False, counters={})
    submitter.submit_entry.return_value = {"admitted": True}
    adapter = pf.IbkrPaperAdapter(tmp_path, submitter=submitter)
    adapter.write_status = Mock()
    result = adapter.submit_guarded_entry(
        symbol="SYN", side="LONG", ref_price=D(100), session="RTH", now_utc=NOW
    )
    assert result["admitted"]
    assert result["equity_freshness_status"] == "UNVERIFIED_PLACEHOLDER_DEFAULT"
    assert result["broker_observed_equity_usd"] is None
    assert result["post_cap_final_qty"] == submitter.submit_entry.call_args.kwargs["qty"]
