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


def test_submit_uses_new_observation_without_mutating_plan_or_journal(
    farm: pf.PaperFarmCoordinator,
) -> None:
    lane = farm.lanes["ALPACA_PA1"]
    snapshot = lane.trading_client.snapshot
    snapshot.equity = "115000"
    lane.sync_broker_fills_and_status(publish_status=False)
    plan = _plan(lane, datetime.now(UTC))
    original = plan.model_dump_json().encode()
    evidence = plan.sizing
    assert evidence["equity_freshness_status"] == "FRESH_BROKER_OBSERVED"
    assert D(evidence["sizing_equity_usd"]) == 115000
    returned = plan.sizing
    returned["equity_basis_source"] = "changed"
    returned["cost_unavailable_reasons"].clear()
    assert plan.sizing == evidence and plan.sizing["cost_unavailable_reasons"]

    snapshot.equity = "85000"
    lane.sync_broker_fills_and_status(publish_status=False)
    observed = lane.broker_equity_synced_at_utc
    assert observed and observed != evidence["broker_equity_observed_at_utc"]
    receipt = lane.submit_guarded_entry(
        symbol=plan.symbol,
        side=plan.side,
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session=plan.session,
        origin=plan.origin,
        entry_plan=plan,
    )
    assert receipt is not None
    assert receipt["equity_freshness_status"] == "FRESH_BROKER_OBSERVED"
    assert receipt["broker_equity_observed_at_utc"] == observed
    assert receipt["equity_basis_source"] == "ALPACA_GET_ACCOUNT"
    assert D(receipt["sizing_equity_usd"]) == D(receipt["broker_observed_equity_usd"]) == 85000
    expected = pf.rk.size_position_by_risk(
        equity=D(85000),
        entry_price=D(receipt["entry_price"]),
        stop_price=D(str(receipt["stop_price"])),
        risk_per_trade_pct=D(receipt["risk_per_trade_pct"]),
        max_notional_pct=D(receipt["max_notional_pct"]),
    )
    assert receipt["qty"] == receipt["post_cap_final_qty"] == expected < plan.qty
    assert plan.sizing == evidence
    assert plan.model_dump_json().encode() == original
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        persisted = db.execute("SELECT strategy_assignment FROM paper_entry_decisions").fetchall()
    assert len(persisted) == 1 and persisted[0][0].encode() == original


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


def test_desk_steps_rounding_and_binding() -> None:
    from tier0_sota.live.paper_equity import PaperEquity

    for stop, binding, cases in (
        (95, "RISK_BOUND", [(85000, 85), (100000, 100), (115000, 115), (100999, 100)]),
        (98, "NOTIONAL_BOUND", [(85000, 170), (100000, 200), (115000, 230), (100499, 200)]),
        (95, "FLOORED_TO_ZERO", [(100, 0)]),
    ):
        for amount, expected in cases:
            qty = pf.rk.size_position_by_risk(
                equity=D(amount), entry_price=D(100), stop_price=D(stop)
            )
            row = PaperEquity("SYN", "PAPER", D(amount)).sizing(
                NOW, D(100), D(stop), D("0.0050"), D("0.20"), qty
            )
            assert qty == row["pre_cap_qty"] == row["post_cap_final_qty"] == expected
            assert row["sizing_binding_constraint"] == binding
            assert D(row["raw_risk_shares"]) == D(amount) * D("0.0050") / (100 - stop)
            assert D(row["raw_notional_shares"]) == D(amount) * D("0.20") / 100
            assert int(D(row["raw_risk_shares"])) == row["floored_risk_shares"]
            assert int(D(row["raw_notional_shares"])) == row["floored_notional_shares"]


def test_cross_lane_missing_and_older_reads(farm: pf.PaperFarmCoordinator) -> None:
    runner.refresh_accounts(farm, datetime.now(UTC), "RTH", publish=False, record_fuse=False)
    lanes = list(farm.lanes.values())
    for i, lane in enumerate(lanes):
        before = lane.paper_equity()
        other = lanes[(i + 1) % len(lanes)]
        lane.trading_client.snapshot = other.trading_client.snapshot
        lane.sync_broker_fills_and_status(publish_status=False)
        assert lane.paper_equity() == before
        lane.observe_paper_equity(D(1), NOW)
        assert lane.paper_equity() == before
        assert before.amount != other.paper_equity().amount
        assert before.venue == lane.venue_profile


def test_missing_equity_and_unobserved_attribution(farm: pf.PaperFarmCoordinator) -> None:
    lane = next(iter(farm.lanes.values()))
    for val in (None, "0", "NaN"):
        lane.trading_client.snapshot.equity = val
        lane.sync_broker_fills_and_status(publish_status=False)
        row = _plan(lane, NOW).sizing
        assert row["equity_freshness_status"] == "UNVERIFIED_PLACEHOLDER_DEFAULT"
        assert row["broker_observed_equity_usd"] is None
        assert row["broker_equity_observed_at_utc"] is None
    lane.trading_client.snapshot.equity = "115000"
    lane.sync_broker_fills_and_status(publish_status=False)
    row = _plan(lane, datetime.now(UTC)).sizing
    assert row["equity_valuation_basis"] == "BROKER_MTM_NET_LIQUIDATION"
    assert row["equity_cost_coverage_status"] == "COSTS_PARTIAL_OR_UNAVAILABLE"
    assert row["cost_unavailable_reasons"]
    assert row["external_cashflow_status"] == "EXTERNAL_CASHFLOW_UNOBSERVED"
    for key in (
        "broker_unrealized_pnl_usd",
        "broker_realized_only_equity_est_usd",
        "net_external_cashflow_usd",
        "trading_reinvested_delta_usd",
        "attribution_adjusted_equity_usd",
        "unbilled_cost_adjustment_usd",
        "cost_already_in_broker_equity",
    ):
        assert row[key] is None


def test_funded_reader_unchanged_by_paper_sizing(farm: pf.PaperFarmCoordinator) -> None:
    from tier0_sota.live.execution import _merge_scanner_candidate_rows

    row = {"symbol": "SYN", "last_price": 100, "side": "LONG"}
    doc = {"entries": [row]}
    before = _merge_scanner_candidate_rows(doc)
    runner.refresh_accounts(farm, datetime.now(UTC), "RTH", publish=False, record_fuse=False)
    plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="SYN",
        side="LONG",
        session="RTH",
        market_rows={"SYN": row},
        manifest_dir=farm.manifest_dir,
    )
    assert plan is not None and plan.sizing["broker_observed_equity_usd"]
    assert (
        _merge_scanner_candidate_rows(doc)
        == before
        == {"SYN": {"symbol": "SYN", "last_price": 100, "side": "LONG"}}
    )
    assert plan.sizing.keys().isdisjoint(row)
    assert "sizing" not in plan.model_dump()
    assert "sizing" not in pf.PaperLaneEntryPlan.model_json_schema()["properties"]
    assert pf.PaperLaneEntryPlan.model_validate_json(plan.model_dump_json()).sizing == {}


def test_caps_and_blocked_decisions_across_equities(farm: pf.PaperFarmCoordinator) -> None:
    from tier0_sota import conviction

    for lane in farm.lanes.values():
        lane.sync_broker_fills_and_status(publish_status=False)
        amount = lane.start_equity
        for margin, symbol in ((True, "SYN"), (False, "TEST")):
            lane.margin_snapshot = conviction.BrokerMarginSnapshot(
                equity_usd=amount,
                buying_power_usd=D(150),
                effective_buying_power_usd=D(150),
                regt_buying_power_usd=D(150),
            )
            result = lane.submit_guarded_entry(
                symbol=symbol,
                side="LONG",
                ref_price=D(100),
                session="RTH",
                asset_margin_policy=conviction.extract_asset_margin_policy(None, symbol=symbol)
                if margin
                else None,
                max_qty=None if margin else 1,
            )
            assert result is not None
            assert result["qty"] == result["post_cap_final_qty"] == 1
            assert result["sizing_binding_constraint"] == (
                "CAP_BOUND:margin" if margin else "CAP_BOUND:max_qty"
            )
            assert result["pre_cap_qty"] > 1
            assert D(result["sizing_equity_usd"]) == amount
            assert (
                lane.submit_guarded_entry(
                    symbol=symbol, side="LONG", ref_price=D(100), session="RTH"
                )
                is None
            )
            farm.symbol_lock.release(symbol, lane.account)


def test_ibkr_stale_probe_and_wrong_venue(tmp_path: Path) -> None:
    adapter = pf.IbkrPaperAdapter(tmp_path)
    at = NOW
    adapter.write_status(
        gateway_ready=True,
        now_utc=at,
        equity=50000.0,
        probe={
            "account_id": "DUSYNTH",
            "probe_checked_at_utc": (at - timedelta(seconds=400)).isoformat(),
            "equity_is_usd": True,
        },
    )
    plan = adapter.plan_guarded_order(symbol="SYN", side="LONG", ref_price=D(100), now_utc=at)
    assert plan and plan["equity_freshness_status"] == "STALE_RETAINED_BROKER_EQUITY"
    assert plan["equity_observation_age_secs"] == 400
    assert D(plan["sizing_equity_usd"]) == 50000
    assert pf.IbkrPaperAdapter(tmp_path, port=7497).verified_equity(now_utc=at) is None
    adapter.submitter = Mock(account_id="DUOTHER")
    assert adapter.verified_equity(now_utc=at, max_age_secs=600) is None


def test_fill_replay_updates_next_size_without_adding_pnl(farm: pf.PaperFarmCoordinator) -> None:
    lane = next(iter(farm.lanes.values()))
    lane.sync_broker_fills_and_status(publish_status=False)
    broker = lane.trading_client
    first = lane.submit_guarded_entry(symbol="SYN", side="LONG", ref_price=D(100), session="RTH")
    assert first
    broker.snapshot.equity = "115000"
    activity = {
        "id": "synthetic-fill",
        "order_id": first["broker_order_id"],
        "symbol": "SYN",
        "side": "buy",
        "qty": "1",
        "cum_qty": "1",
        "price": "100",
        "transaction_time": datetime.now(UTC).isoformat(),
    }
    broker.get = Mock(side_effect=[[activity], []])
    assert runner.reconcile_fills(lane) == 1
    second = lane.submit_guarded_entry(symbol="TEST", side="LONG", ref_price=D(100), session="RTH")
    assert second and D(second["sizing_equity_usd"]) == 115000
    assert second["qty"] > first["qty"]
    assert second["trading_reinvested_delta_usd"] is None


def test_ibkr_probe_survives_observation_and_sizes_submission(tmp_path: Path) -> None:
    adapter = pf.IbkrPaperAdapter(tmp_path)
    stamp = (NOW - timedelta(seconds=100)).isoformat()
    adapter.write_status(
        gateway_ready=True,
        now_utc=NOW,
        equity=85000.0,
        probe={"account_id": "DUSYNTH", "probe_checked_at_utc": stamp, "equity_is_usd": True},
    )
    adapter.write_status(gateway_ready=True, now_utc=NOW, equity=None, observation=True)
    submitter = Mock(include_early_supported=False, account_id="DUSYNTH", counters={})
    submitter.submit_entry.return_value = {"admitted": True}
    adapter.submitter = submitter
    adapter.write_status = Mock()
    for seconds in (0, 201):
        at = NOW + timedelta(seconds=seconds)
        result = adapter.submit_guarded_entry(
            symbol="SYN",
            side="LONG",
            ref_price=D(100),
            session="RTH",
            now_utc=at,
        )
        assert result["admitted"]
        assert result["probe_checked_at_utc"] == stamp
        assert result["equity_freshness_status"] == (
            "FRESH_BROKER_OBSERVED" if seconds == 0 else "STALE_RETAINED_BROKER_EQUITY"
        )
        assert result["equity_observation_age_secs"] == seconds + 100
        assert result["equity_basis_source"] == "IBKR_USD_NET_LIQUIDATION"
        assert D(result["sizing_equity_usd"]) == 85000
        assert result["post_cap_final_qty"] == submitter.submit_entry.call_args.kwargs["qty"]
        assert adapter.write_status.call_args.kwargs["equity"] is None


def test_ibkr_missing_clock_or_non_usd_never_verified(tmp_path: Path) -> None:
    adapter = pf.IbkrPaperAdapter(tmp_path)
    for probe in (
        None,
        {"account_id": "DUSYNTH", "equity_is_usd": True},
        {"account_id": "DUSYNTH", "probe_checked_at_utc": NOW.isoformat(), "equity_is_usd": False},
        {"account_id": "DUSYNTH", "probe_checked_at_utc": "invalid", "equity_is_usd": True},
    ):
        adapter.write_status(gateway_ready=True, now_utc=NOW, probe=probe)
        assert adapter.verified_equity(now_utc=NOW) is None
        plan = adapter.plan_guarded_order(symbol="SYN", side="LONG", ref_price=D(100), now_utc=NOW)
        assert plan and plan["equity_freshness_status"] == "UNVERIFIED_PLACEHOLDER_DEFAULT"
        assert plan["broker_observed_equity_usd"] is None
        adapter.symbol_lock.release("SYN", pf.IBKR_PAPER_ACCOUNT)


def test_supervisor_replay_preserves_read_clock_and_lane(
    farm: pf.PaperFarmCoordinator, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamp = (NOW - timedelta(seconds=70)).isoformat()
    snapshots = {
        name: {
            "equity": lane.trading_client.snapshot.equity,
            "last_equity": "100000",
            "synced_at_utc": stamp,
            "source": "execution_supervisor_broker_refresh",
        }
        for name, lane in farm.lanes.items()
    }
    monkeypatch.setattr(
        runner,
        "_read_json_dict",
        lambda path: {
            "status": "SUPERVISING",
            "generated_at_utc": NOW.isoformat(),
            "account_equity_snapshots": snapshots,
        },
    )
    runner.refresh_accounts(farm, NOW, "RTH", publish=False, prefer_execution_status=True)
    for name, lane in farm.lanes.items():
        row = _plan(lane, NOW).sizing
        assert row["broker_equity_observed_at_utc"] == stamp
        assert row["equity_observation_age_secs"] == 70
        assert row["sizing_equity_usd"] == snapshots[name]["equity"]
        assert row["equity_lane"] == name
        assert row["equity_basis_source"] == "ALPACA_GET_ACCOUNT"


def test_ibkr_submission_ignores_foreign_equity_cap(farm: pf.PaperFarmCoordinator) -> None:
    lane = next(iter(farm.lanes.values()))
    foreign = _plan(lane, NOW).model_copy(update={"qty": 1})
    submitter = Mock(include_early_supported=False, counters={})
    submitter.submit_entry.return_value = {"admitted": True}
    farm.ibkr.submitter = submitter
    farm.ibkr.write_status = Mock()
    result = farm.ibkr.submit_guarded_entry(
        symbol="SYN",
        side="LONG",
        ref_price=D(100),
        session="RTH",
        entry_plan=foreign,
        now_utc=NOW,
    )
    assert result["admitted"] and result["post_cap_final_qty"] > foreign.qty
    assert result["equity_lane"] == pf.IBKR_PAPER_ACCOUNT


def test_stale_or_failed_followup_keeps_last_observation(farm: pf.PaperFarmCoordinator) -> None:
    lane = next(iter(farm.lanes.values()))
    lane.sync_broker_fills_and_status(publish_status=False)
    before = lane.paper_equity()
    assert before.observed_at is not None
    lane.trading_client.snapshot.equity = None
    lane.sync_broker_fills_and_status(publish_status=False)
    assert lane.paper_equity() == before
    fresh = _plan(lane, before.observed_at + timedelta(seconds=300))
    stale = _plan(lane, before.observed_at + timedelta(seconds=301))
    assert fresh.qty == stale.qty
    assert fresh.sizing["equity_freshness_status"] == "FRESH_BROKER_OBSERVED"
    assert stale.sizing["equity_freshness_status"] == "STALE_RETAINED_BROKER_EQUITY"
    assert (
        fresh.sizing["broker_equity_observed_at_utc"]
        == stale.sizing["broker_equity_observed_at_utc"]
    )
