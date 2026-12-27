"""Sunday 20:00 ET Tier-1 handoff, against the in-memory broker (no credentials or sockets)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import StopOrderRequest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import Gauge, InMemoryMetricReader
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim
from tests.test_live_runner_modes import _live_env
from tests.test_live_tiers import _P3Drive

from tier0_sota import engine
from tier0_sota.live import execution, paper_farm, performance, runner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_CLOSED = datetime(2026, 11, 29, 19, 59, 59, tzinfo=ZoneInfo("America/New_York"))
_OPEN = _CLOSED + timedelta(seconds=2)
_SHARES = {"ANT": 9, "ARM": 22, "MU": 2, "PLTR": 2, "SNDK": 25, "SOXL": 82, "SOXS": 24}


def _use_sim_clock(monkeypatch: pytest.MonkeyPatch, sim: FaultInjectingAlpacaSim) -> None:
    # Only replace the supervisor's clock, never the session classifier or asyncio's timers.
    class DateTimeMeta(type):
        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, datetime)  # alpaca-py supplies ordinary datetimes

    class SimDateTime(datetime, metaclass=DateTimeMeta):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> SimDateTime:
            return cls.fromtimestamp(sim.now.timestamp(), tz)

    clock = SimpleNamespace(
        time_ns=lambda: sim.virtual_clock.now_ns,
        time=lambda: sim.now.timestamp(),
        monotonic=lambda: 1000 + (sim.now - _CLOSED).total_seconds(),
    )
    monkeypatch.setattr(execution, "time", clock)
    monkeypatch.setattr(runner, "time", clock)
    monkeypatch.setattr(execution, "datetime", SimDateTime)
    monkeypatch.setattr(runner, "datetime", SimDateTime)


def _coverage(
    farm: paper_farm.AlpacaLiveVenueCoordinator,
    guards: dict[str, execution.Guard],
    sim: FaultInjectingAlpacaSim,
) -> dict[str, Any]:
    (account,) = farm.required_accounts
    prints = [guard.last_trade_ts for guard in guards.values() if guard.last_trade_ts is not None]
    return execution.build_lossless_coverage_record(
        farm,
        guards,
        {account: {p.symbol: p for p in sim.get_all_positions()}},
        now_utc=sim.now,
        session=sim.market_session,
        last_feed_trade={DataFeed.BOATS: max(prints)} if prints else {},
    )


def _print(sim: FaultInjectingAlpacaSim, guard: execution.Guard, price: Decimal) -> None:
    sim.set_price(guard.symbol, price)
    assert execution.drive_guard_price(
        guard, price, sim.market_session, trade_ts=sim.now, now_utc=sim.now
    )
    assert guard.protection_fault_code is None


def test_seven_owner_positions_acquire_overnight_stop_limit_supervision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = FaultInjectingAlpacaSim(paper=False, start=_CLOSED)
    _use_sim_clock(monkeypatch, sim)
    assert engine.classify_us_equity_session_et(sim.virtual_clock.now_ns) == "CLOSED"
    for symbol, qty in _SHARES.items():
        sim.set_asset(symbol, attributes=["overnight_tradable"])
        # Synthetic marks. SOXS's legacy native stop is 10.8% below its 100 mark;
        # it must not loosen the tighter synthetic floor.
        mark = "92.39" if symbol == "ANT" else "100.00"
        sim.open_position(symbol, qty, mark)
        stop = {"ANT": 91.47, "SOXS": 89.20}.get(symbol, 99.00)
        sim.submit_order(
            StopOrderRequest(
                symbol=symbol,
                qty=8 if symbol == "ANT" else qty,
                stop_price=stop,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
            )
        )

    live_dir = tmp_path / "live" / "manifests"
    farm = paper_farm.AlpacaLiveVenueCoordinator(
        live_dir, trading_client=sim, autonomous_opt_in=False
    )
    (lane,) = farm.lanes.values()
    assert lane.live_execution_enabled is False
    monkeypatch.setattr(runner, "verify_live_environment", lambda: False)
    monkeypatch.setattr(runner, "build_live_venue_coordinator", lambda *a, **kw: farm)
    sim.reset_call_log()
    check = runner.run_live_self_check(live_dir, shared_dir=tmp_path / "shared")
    ant = next(row for row in check["positions"] if row["symbol"] == "ANT")
    assert check["session"] == "CLOSED" and ant["action"] == "ATTACH_STOP"
    assert ant["would_attach"]["qty"] == 1
    assert Decimal(ant["would_attach"]["stop_price"]) == Decimal("91.47")
    assert sim.mutating_call_count == 0

    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        farm, guards, session=sim.market_session, now_utc=sim.now
    )
    closed = _coverage(farm, guards, sim)
    assert closed["position_shares_total"] == closed["unprotected_shares_count"] == 166
    assert {r["mode"] for r in closed["share_protection_table"]} == {"UNPROTECTED:MARKET_CLOSED"}
    assert closed["entry_hold_positions"] == [f"{lane.account}:ANT"]
    assert execution.ensure_native_protective_stops(
        farm, guards, session=sim.market_session, now_utc=sim.now
    ) == [f"{lane.account}:ANT:STOP_ATTACHED"]
    (attach,) = sim.calls("submit_order")
    assert attach.payload["symbol"] == "ANT" and Decimal(str(attach.payload["qty"])) == 1
    assert Decimal(str(attach.payload["stop_price"])) == Decimal("91.47")

    sim.set_time(_OPEN)
    assert engine.classify_us_equity_session_et(sim.virtual_clock.now_ns) == "OVERNIGHT"
    assert _coverage(farm, guards, sim)["unprotected_shares_count"] == 166  # no prints yet
    assert set(guards) == set(_SHARES)
    ordered_symbols = list(guards)
    for idx, symbol in enumerate(ordered_symbols):
        guard = guards[symbol]
        mark = sim.price(symbol)
        assert mark is not None
        _print(sim, guard, mark)
        snap = guard.to_position_snapshot(sim.market_session)
        assert snap["outside_rth"] is True and snap["order_mode"] == "STOP_LIMIT"
        assert (
            snap["collar_bps"] == 50
            and guard.execution_mechanism == "SYNTHETIC_BOATS_COLLARED_LIMIT"
        )
        if idx == len(ordered_symbols) - 2:
            waiting = ordered_symbols[-1]
            partial = _coverage(farm, guards, sim)
            assert partial["all_shares_protected"] is False
            assert partial["unprotected_shares_count"] == _SHARES[waiting]
    assert guards["SOXS"].stop >= Decimal("98.00")
    covered = _coverage(farm, guards, sim)
    assert covered["all_shares_protected"] is True and covered["unprotected_shares_count"] == 0
    assert covered["entry_hold_positions"] == [] and covered["natively_protected_shares"] == 0
    assert covered["synthetically_supervised_shares"] == 166
    assert {
        row["symbol"]: (row["synthetically_supervised_shares"], row["mode"])
        for row in covered["share_protection_table"]
    } == {s: (q, "SYNTHETIC_TICK_SUPERVISED") for s, q in _SHARES.items()}

    # A favorable print tightens each guard and persists the overnight supervision.
    sim.advance(1)
    for symbol, guard in guards.items():
        _print(sim, guard, Decimal("93.39" if symbol == "ANT" else "101.00"))
        sup = lane.supervised_stops[guard.client_id]
        assert (sup.session, sup.status, sup.qty, sup.collar_bps) == (
            "OVERNIGHT",
            "ARMED",
            _SHARES[symbol],
            50,
        )

    # Cross the tighter synthetic floors. Native GTC orders must release the reserved
    # shares before the limit exits can fill (ANT has two such orders, all others one).
    sim.reset_call_log()
    for _ in range(3):
        sim.advance(1)
        for symbol, guard in guards.items():
            if sim.inspect_position(symbol) is not None:
                _print(sim, guard, Decimal("92" if symbol == "ANT" else "100"))
    assert sim.get_all_positions() == []
    exits = sim.calls("submit_order")
    assert len(exits) == len(_SHARES)
    for call in exits:
        req = call.payload
        assert req["type"] == "limit" and req["side"] == "sell" and req["extended_hours"] is True
        assert Decimal(str(req["qty"])) == _SHARES[req["symbol"]]
        assert Decimal(str(req["limit_price"])) == Decimal(
            "91.54" if req["symbol"] == "ANT" else "99.50"
        )


def test_rule612_unknown_positions_do_not_publish_zero(tmp_path: Path) -> None:
    field = "existing_stops_rule_612_compliant"
    rows: list[dict[str, Any]] = [
        {"symbol": "ANT", field: True},
        {"symbol": "SOXS", field: False},
        {"symbol": "PLTR", field: None},
        {"symbol": "SOXL", field: 0},
        {"symbol": "ARM", field: "false"},
        {"symbol": "MU"},
    ]
    (tmp_path / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps({"generated_at_utc": datetime.now(UTC).isoformat(), "open_positions": rows}),
        encoding="utf-8",
    )
    manifest = performance.aggregate_paper_farm_performance(tmp_path)
    expected = {"ANT": 1.0, "SOXS": 0.0}
    positions = manifest["live_tier1_telemetry"]["open_positions"]
    assert {p["symbol"]: p["rule612_compliant"] for p in positions} == {
        row["symbol"]: expected.get(row["symbol"]) for row in rows
    }

    registry, _ = performance.export_prometheus_metrics(manifest)
    for row in rows:
        assert registry.get_sample_value(
            "tier0_live_position_rule612_compliant", {"symbol": row["symbol"], "side": "LONG"}
        ) == expected.get(row["symbol"])

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    try:
        performance.record_otel_metrics(manifest, meter_provider=provider)
        metrics = reader.get_metrics_data()
        assert metrics is not None
        (metric,) = (
            m
            for resource in metrics.resource_metrics
            for scope in resource.scope_metrics
            for m in scope.metrics
            if m.name == "tier0.live.position.rule612_compliant"
        )
        assert isinstance(metric.data, Gauge)
        assert {
            (p.attributes or {})["symbol"]: p.value for p in metric.data.data_points
        } == expected

        # Reused MeterProvider must never emit stale Rule-612 values when positions turn unknown.
        def _read_rule612(open_positions: list[dict[str, Any]]) -> dict[str, float]:
            (tmp_path / "live_account_tier1_telemetry_manifest.json").write_text(
                json.dumps(
                    {
                        "generated_at_utc": datetime.now(UTC).isoformat(),
                        "open_positions": open_positions,
                    }
                ),
                encoding="utf-8",
            )
            performance.record_otel_metrics(
                performance.aggregate_paper_farm_performance(tmp_path),
                meter_provider=provider,
            )
            data = reader.get_metrics_data()
            if data is None:
                return {}
            out: dict[str, float] = {}
            for resource in data.resource_metrics:
                for scope in resource.scope_metrics:
                    for m in scope.metrics:
                        if m.name == "tier0.live.position.rule612_compliant":
                            assert isinstance(m.data, Gauge)
                            for pt in m.data.data_points:
                                out[str((pt.attributes or {})["symbol"])] = float(pt.value)
            return out

        assert (
            _read_rule612([{"symbol": "ANT", field: None}, {"symbol": "SOXS", field: None}]) == {}
        )
        assert _read_rule612([{"symbol": "ANT", field: False}]) == {"ANT": 0.0}
        assert _read_rule612([{"symbol": "ANT", field: None}]) == {}
    finally:
        provider.shutdown()


def test_pa1_crossed_stop_exits_on_first_overnight_print_and_clears_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sims = {
        acct: FaultInjectingAlpacaSim(start=_CLOSED, equity=5_000_000)
        for acct in paper_farm.ALPACA_LANE_PROFILES
    }
    sim = sims["ALPACA_PA1"]
    _use_sim_clock(monkeypatch, sim)
    sim.set_asset("SOXL", attributes=["overnight_tradable"])
    sim.open_position("SOXL", 66_667, "36.50")
    farm = paper_farm.PaperFarmCoordinator(
        tmp_path, alpaca_clients=sims, alpaca_rate_budget_max_rpm=200
    )
    # The supervisor will restore this existing guard, not re-anchor it to the lower mark.
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, now_utc=sim.now)
    sim.set_price("SOXL", "36")
    assert guard.stop > 36
    sim.reset_call_log()

    def first_print(ctx: SimpleNamespace) -> None:
        for broker in sims.values():
            broker.set_time(_OPEN)
        ctx.drive.streams[DataFeed.BOATS].deliver("SOXL", "36", sim.now)

    drive = _P3Drive({2: first_print}, ticks=2)
    # Deliver callbacks to the actual handler synchronously; no executor/loop wakeup race.
    monkeypatch.setattr(
        execution,
        "asyncio",
        SimpleNamespace(to_thread=AsyncMock(side_effect=lambda fn, *args: fn(*args))),
    )
    monkeypatch.setattr(execution, "wait", drive.wait)
    monkeypatch.setattr(execution, "_atomic_write_json", drive.write_json)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "StockDataStream", lambda *args, feed: drive.streams[feed])
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=object())
    )
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda directory: farm)
    monkeypatch.setattr(farm, "trade_update_streams", lambda: {})
    execution.run_execution(
        tmp_path, valkey_publisher=execution.ValkeyExecutionPublisher(enabled=False)
    )

    docs = drive.docs[execution.LOSSLESS_COVERAGE_MANIFEST]
    held, flat = docs[0], docs[-1]
    assert held["session"] == "CLOSED" and held["position_shares_total"] == 66_667
    assert held["entry_hold"]["held"] is True and held["entry_hold"]["positions"] == [
        "ALPACA_PA1:SOXL"
    ]
    assert any(
        "ALPACA_PA1:SOXL:STOP_AT_OR_THROUGH_BROKER_PRICE" in doc["stop_coverage"]["last_actions"]
        for doc in drive.docs["paper_farm_execution_status.json"]
    )
    (order,) = sim.calls("submit_order")
    assert order.at == _OPEN and order.payload["extended_hours"] is True
    assert order.payload["type"] == "limit" and order.payload["side"] == "sell"
    assert Decimal(str(order.payload["qty"])) == 66_667
    assert Decimal(str(order.payload["limit_price"])) == Decimal("35.82")
    assert sim.inspect_position("SOXL") is None
    assert flat["session"] == "OVERNIGHT" and flat["complete"] is True
    assert flat["position_shares_total"] == flat["unprotected_shares_count"] == 0
    assert flat["entry_hold"]["held"] is False and flat["entry_hold"]["positions"] == []
    assert flat["entry_hold"]["holds_total"] == 1
    assert flat["entry_hold"]["last_cleared_utc"] == _OPEN.astimezone(UTC).isoformat()


def test_tier3_off_preserves_owner_flatten_first_reverse_and_60s_reentry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = FaultInjectingAlpacaSim(paper=False, start=_CLOSED)
    _use_sim_clock(monkeypatch, sim)
    for sym in ("SOXL", "SOXS"):
        sim.set_asset(sym, attributes=["overnight_tradable"])
        sim.set_price(sym, "100")
    sim.open_position("SOXL", 82, "100")
    monkeypatch.setattr(runner, "_scan_forbidden_live_ports", lambda: [])
    opt_in = runner.verify_live_environment(_live_env(LIVE_EXECUTION_ENABLED="false"))
    farm = paper_farm.AlpacaLiveVenueCoordinator(
        tmp_path / "live", trading_client=sim, autonomous_opt_in=opt_in
    )
    (lane,) = farm.lanes.values()
    assert lane.live_execution_enabled is False
    guards: dict[str, execution.Guard] = {}
    (owner,) = execution.adopt_unmanaged_broker_positions(farm, guards, now_utc=sim.now)
    execution.ensure_native_protective_stops(
        farm, guards, session=sim.market_session, now_utc=sim.now
    )

    sim.set_time(_OPEN)
    runner.refresh_accounts(farm, sim.now, sim.market_session, publish=False)
    assert lane.entry_hold_reason("AUTONOMOUS_ENTRY", leg_merit=True) == "HOLD_TIER_NOT_GRANTED"
    sim.reset_call_log()
    assert (
        lane.submit_guarded_entry(
            symbol="SOXS",
            side="LONG",
            ref_price=Decimal(100),
            session=sim.market_session,
            overnight_tradable=True,
            leg_merit=True,
            now_s=sim.now.timestamp(),
        )
        is None
    )
    assert sim.mutating_call_count == 0

    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}

    def reconcile() -> dict[str, list[str]]:
        nonlocal guards
        inventory = runner.refresh_accounts(farm, sim.now, sim.market_session, publish=False)
        previous = guards
        guards = execution.restore_guards(farm, inventory, existing_guards=previous)
        return execution.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards=previous,
            active_guards=guards,
            positions=inventory,
            pending_reverses=pending,
            reentry_cooldowns=cooldowns,
            session=sim.market_session,
            now_utc=sim.now,
        )

    # The first tick must release the resting stop. While the owner still holds SOXL
    # the opposite leg may be staged on the guard, but cannot enter the dispatch queue.
    owner.flatten_first_climax_reverse(Decimal(100), sim.market_session, now_utc=sim.now)
    assert sim.inspect_position("SOXL") is not None
    assert reconcile()["enqueued_reverses"] == [] and not pending
    assert sim.calls("submit_order") == []
    sim.advance(1)
    _print(sim, guards["SOXL"], Decimal(100))
    assert sim.inspect_position("SOXL") is None
    assert reconcile()["enqueued_reverses"] == ["SOXS"]
    candidate = pending["SOXS"]
    assert (
        candidate.source_client_id == owner.client_id
        and candidate.entry_authority == "OWNER_LINEAGE"
    )
    assert candidate.flatten_first and not candidate.live_execution_enabled

    # Overnight reverse uses a long inverse ETF, not an overnight short. Run the real
    # admission gates with an offline positive TCA receipt and a fresh two-sided quote.
    (tmp_path / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "duckdb_tca_rows": 1,
                "parity_within_2x_envelope": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": sim.now.isoformat(),
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "SOXS",
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "bar_close_utc": sim.now.isoformat(),
                        "last_price": 100,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    inventory = runner.refresh_accounts(farm, sim.now, sim.market_session, publish=False)
    assert inventory == {lane.account: {}}
    audit = execution.build_lossless_coverage_record(
        farm, guards, inventory, session=sim.market_session, now_utc=sim.now, last_feed_trade={}
    )
    assert audit["all_shares_protected"] is True
    quote = SimpleNamespace(
        bid_price=100, ask_price=100.01, bid_size=1, ask_size=1, timestamp=sim.now
    )
    assert execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        guards=guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        feed=DataFeed.BOATS,
        session=sim.market_session,
        data=SimpleNamespace(get_stock_latest_quote=lambda request: {"SOXS": quote}),
        trade=SimpleNamespace(symbol="SOXS", price=100, timestamp=sim.now),
        now_utc=sim.now,
        coverage_snapshot=audit
        | {"complete": True, "accounts_not_read": [], "observed_mono": execution.time.monotonic()},
    ) == (True, "AUTO_REVERSE_DISPATCHED")
    assert sim.inspect_position("SOXS") is not None and not pending

    # Exit the hedge before attempting to buy the original side again.
    flat_at = sim.now
    sim.advance(1)
    _print(sim, guards["SOXS"], Decimal(99))
    assert sim.get_all_positions() == []
    cooldown = cooldowns["SOXL"]
    for seconds, expected in [
        (59, (False, "REENTRY_COOLDOWN_ACTIVE")),
        (60, (True, "RAPID_REENTRY_READY")),
    ]:
        sim.set_time(flat_at + timedelta(seconds=seconds))
        assert (
            execution.is_rapid_reentry_ready_for_lane(lane, cooldown, side="LONG", now_utc=sim.now)
            == expected
        )
    assert execution._symbol_has_owner_lineage(lane, "SOXL")
    entry = lane.submit_guarded_entry(
        symbol="SOXL",
        side="LONG",
        ref_price=Decimal(100),
        session=sim.market_session,
        now_s=sim.now.timestamp(),
        overnight_tradable=True,
        entry_authority="OWNER_LINEAGE",
        origin="RAPID_REENTRY_60S",
        max_qty=1,
    )
    assert entry is not None and sim.inspect_position("SOXL") is not None
    buy = sim.calls("submit_order")[-1]
    assert buy.payload["symbol"] == "SOXL" and buy.at == flat_at + timedelta(seconds=60)
    assert lane.supervised_stops[entry["broker_order_id"]].status == "ARMED"


def test_workstation_resource_telemetry_and_otel_host_gauges() -> None:
    """Workstation resource telemetry and record_otel_metrics emit all tier0.host.* gauges."""
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint

    from tier0_sota.live.performance import (
        collect_workstation_resource_telemetry,
        record_otel_metrics,
    )

    stats = collect_workstation_resource_telemetry(probe_gpu=False)
    assert stats["gpu_probe_ok"] == 0.0
    for key in (
        "swap_total_bytes",
        "swap_used_bytes",
        "tmp_used_pct",
        "cgroup_user_cpu_weight",
        "cgroup_system_cpu_weight",
        "peer_worktrees_count",
    ):
        assert key in stats and isinstance(stats[key], float) and stats[key] >= 0.0

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    sample_host = {
        "gpu_probe_ok": 1.0,
        "gpu_utilization_pct": 18.0,
        "gpu_memory_used_mib": 4096.0,
        "gpu_memory_total_mib": 24564.0,
        "swap_total_bytes": 34359738368.0,
        "swap_used_bytes": 0.0,
        "tmp_used_pct": 3.5,
        "cgroup_user_cpu_weight": 200.0,
        "cgroup_system_cpu_weight": 400.0,
        "peer_worktrees_count": 10.0,
    }
    try:
        record_otel_metrics(
            {"per_lane": {}, "summary": {}, "tv_half_auto": {}},
            meter_provider=provider,
            host_telemetry=sample_host,
        )
        data = reader.get_metrics_data()
        assert data is not None
        recorded: dict[str, tuple[float, dict[str, object]]] = {}
        for rm in data.resource_metrics:
            for sm in rm.scope_metrics:
                for metric in sm.metrics:
                    if metric.name.startswith("tier0.host."):
                        dp = metric.data.data_points[0]
                        assert isinstance(dp, NumberDataPoint)
                        recorded[metric.name] = (float(dp.value), dict(dp.attributes or {}))
    finally:
        provider.shutdown()

    expected = {
        "tier0.host.gpu.probe_ok": 1.0,
        "tier0.host.gpu.utilization_pct": 18.0,
        "tier0.host.gpu.memory_used_mib": 4096.0,
        "tier0.host.gpu.memory_total_mib": 24564.0,
        "tier0.host.swap.total_bytes": 34359738368.0,
        "tier0.host.swap.used_bytes": 0.0,
        "tier0.host.tmp.used_pct": 3.5,
        "tier0.host.cgroup.user_cpu_weight": 200.0,
        "tier0.host.cgroup.system_cpu_weight": 400.0,
        "tier0.host.peer_worktrees_count": 10.0,
    }
    for name, val in expected.items():
        assert name in recorded, f"Missing OTel host gauge {name}"
        got_val, got_attrs = recorded[name]
        assert got_val == pytest.approx(val)
        assert got_attrs == {"scope": "workstation"}


def test_workstation_telemetry_dashboard_uses_per_target_cpu_count() -> None:
    """Workstation Grafana dashboard must never hardcode 'of 48' and must query per-target CPUs."""
    dash_path = (
        Path(__file__).resolve().parent.parent
        / "docker"
        / "grafana"
        / "dashboards"
        / "tier0-workstation-telemetry.json"
    )
    raw_text = dash_path.read_text(encoding="utf-8")
    assert "of 48" not in raw_text.lower(), "Hardcoded 'of 48' must be removed"

    dash = json.loads(raw_text)
    assert dash["uid"] == "tier0-workstation-telemetry"
    assert dash["schemaVersion"] >= 39
    assert len(dash["panels"]) == 7

    panels_by_id = {p["id"]: p for p in dash["panels"]}
    panel2 = panels_by_id[2]
    assert "48" not in panel2["title"]
    assert panel2["fieldConfig"]["defaults"].get("noValue") == "No data"
    targets2 = {t["refId"]: t for t in panel2["targets"]}
    assert "by (job, instance)" in targets2["A"]["expr"]
    assert "system_cpu_time_seconds_total" in targets2["A"]["expr"]
    assert "B" in targets2
    cpu_count_expr = targets2["B"]["expr"]
    assert "max by (job, instance) (system_cpu_logical_count)" in cpu_count_expr
    assert "count by (job, instance)" in cpu_count_expr
    assert "system_cpu_time_seconds_total" in cpu_count_expr

    panel7_targets = {t["refId"]: t for t in panels_by_id[7]["targets"]}
    assert "max by (job, instance) (system_cpu_logical_count)" in panel7_targets["D"]["expr"]
    assert "count by (job, instance)" in panel7_targets["D"]["expr"]
