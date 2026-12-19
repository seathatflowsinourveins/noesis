"""Wave 6: exercise actual paper lane selection, guarded orders, and supervisor readback."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from alpaca.data.enums import DataFeed
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE
from tests.test_execution_auto_reverse_reentry import (
    _FakeDataClient,
    _make_closed_or_open_guard,
    _make_farm,
)
from tests.test_live_tiers import _live_lane

from tier0_sota import conviction, engine, risk
from tier0_sota.live import execution, paper_farm
from tier0_sota.live.paper_farm import (
    IBKR_PAPER_ACCOUNT,
    PaperFarmCoordinator,
    _paper_scanner_rows,
    preferred_situation_lane_order,
    resolve_lane_entry_plan,
    select_situation_lane,
)

D = Decimal
# Legitimate pre-cutover OVERNIGHT BOATS instant: Thu 2026-12-03 22:00 ET.
_PRE_CUTOVER_OVERNIGHT_BOATS_UTC = datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC)


class _AnchoredDateTimeMeta(type):
    def __instancecheck__(cls, obj: object) -> bool:
        return isinstance(obj, datetime)


def _anchored_datetime_cls(fixed_now: datetime) -> type[datetime]:
    utc_now = fixed_now.astimezone(UTC)

    class _AnchoredDateTime(datetime, metaclass=_AnchoredDateTimeMeta):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return utc_now.astimezone(tz) if tz is not None else utc_now.replace(tzinfo=None)

    return _AnchoredDateTime


@pytest.fixture
def farm(tmp_path: Path) -> PaperFarmCoordinator:
    return _make_farm(tmp_path)[0]


def signal(symbol: str, **overrides: Any) -> conviction.ConvictionSignalInput:
    return conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": symbol,
            "as_of_ns": conviction.PREWALL_CUTOFF_UTC_NS,
            "entry_price": "500",
            "research_conviction_score": 95,
            "realized_vol_annual": "0.10",
            "target_vol_annual": "0.35",
            **overrides,
        }
    )


@pytest.mark.parametrize(
    ("archetype", "stage", "account"),
    [
        ("EARLY_EP_MOMENTUM_BURST", None, "ALPACA_PA1"),
        ("CONVICTION_LEVERAGED_ENTRY", "STAGE1_ETF_PROXY", "ALPACA_PA1"),
        ("VCP_BREAKOUT", None, "ALPACA_PA2"),
        ("PEAD_DRIFT", None, "ALPACA_PA2"),
        ("LONG_TERM_CONVICTION_LEADER", None, "ALPACA_PA2"),
        ("CONVICTION_LEVERAGED_ENTRY", "STAGE2_VOL_MARGIN", "ALPACA_PA2"),
        ("EXHAUSTION_HAMMER", None, "ALPACA_PA3"),
        ("CONVICTION_INVERSE_HEDGE", None, "ALPACA_PA3"),
    ],
)
def test_archetypes_override_blind_rotation(farm, archetype, stage, account):
    lane = select_situation_lane(
        farm.lanes,
        archetype=archetype,
        conviction_stage=stage,
        fallback_index=list(farm.lanes).index(account) + 1,
    )
    assert lane is farm.lanes[account]


def test_ready_overnight_etb_or_inverse_fallback(farm):
    args: dict[str, Any] = dict(origin="DIRECT_SHORT_ETB", session="OVERNIGHT", side="SHORT")
    assert preferred_situation_lane_order(**args, ibkr_ready=True) == (
        IBKR_PAPER_ACCOUNT,
        "ALPACA_PA3",
        "ALPACA_PA2",
        "ALPACA_PA1",
    )
    assert preferred_situation_lane_order(natr_pct="0.022") == (
        "ALPACA_PA2",
        "ALPACA_PA3",
        "ALPACA_PA1",
    )
    rows = {
        "NVDA": {
            **MOVER_ADMISSION_EVIDENCE,
            "symbol": "NVDA",
            "shortable": True,
            "easy_to_borrow": True,
            "borrow_source": "alpaca_paper_asset",
            "last_price": 145,
        },
        "NVDS": {"symbol": "NVDS", "last_price": 23},
    }

    def route(ready):
        return farm.route_situations(
            rows["NVDA"], rows, macro_regime=-1, session="OVERNIGHT", ibkr_ready=ready
        )

    assert route(True) is None  # Hold until IBKR status confirms verified DU equity
    farm.ibkr.write_status(gateway_ready=True, equity=100000.0)
    plan = route(True)
    assert (plan.account, plan.lane_id, plan.symbol, plan.side) == (
        IBKR_PAPER_ACCOUNT,
        "IBKR_SMART_24X5",
        "NVDA",
        "SHORT",
    )
    (receipt,) = farm.dispatch_movers([rows["NVDA"]], macro_regime=-1, session="OVERNIGHT")
    assert receipt["plan_only"] and receipt["account"] == IBKR_PAPER_ACCOUNT
    assert receipt["qty"] == plan.qty and "broker_order_id" not in receipt
    assert not farm.symbol_lock.snapshot() and not farm.ibkr.rate_budget._timestamps

    # Two verified IBKR balances produce proportional preview quantities; zero/missing holds.
    farm.ibkr.write_status(gateway_ready=True, equity=25000.0)
    plan_small = route(True)
    assert plan_small is not None and plan_small.qty < plan.qty
    farm.ibkr.write_status(gateway_ready=True, equity=0.0)
    assert route(True) is None
    farm.ibkr.write_status(gateway_ready=True, equity=100000.0)
    assert farm.symbol_lock.try_claim("NVDA", "ALPACA_PA1")
    assert route(False) is None
    farm.symbol_lock.release("NVDA", "ALPACA_PA1")
    fallback_not_ready = route(False)
    assert fallback_not_ready is not None
    assert (
        fallback_not_ready.account,
        fallback_not_ready.lane_id,
        fallback_not_ready.symbol,
        fallback_not_ready.side,
        fallback_not_ready.ref_price,
    ) == (
        "ALPACA_PA3",
        "L3_AVWAP_TIGHT_LOCK",
        "NVDS",
        "LONG",
        D("23"),
    )
    # Owner 20:08 EST PAPER K2 record-only: tripped IBKR PAPER breaker logs/tags override
    # while still routing to IBKR_PAPER_ACCOUNT when gateway is ready.
    assert not farm.ibkr.breaker.update(realized_pnl=D("-1500"))
    assert farm.ibkr.breaker.tripped is True
    assert farm.ibkr.is_under_paper_breaker_override is True
    override_plan = route(True)
    assert override_plan is not None
    assert (
        override_plan.account,
        override_plan.lane_id,
        override_plan.symbol,
        override_plan.side,
        override_plan.ref_price,
    ) == (
        IBKR_PAPER_ACCOUNT,
        "IBKR_SMART_24X5",
        "NVDA",
        "SHORT",
        D("145"),
    )
    # Rejecting control: when IBKR's entry RPM reserve is exhausted, ready=True falls back cleanly.
    saved_ibkr_budget = farm.ibkr.rate_budget
    farm.ibkr.rate_budget = risk.ProtectiveExitRateBudget(10)
    for _ in range(9):
        assert farm.ibkr.rate_budget.try_consume(5, is_exit=False)
    fallback_exhausted = farm.route_situations(
        rows["NVDA"], rows, macro_regime=-1, session="OVERNIGHT", ibkr_ready=True, now_s=5
    )
    assert fallback_exhausted is not None
    assert (
        fallback_exhausted.account,
        fallback_exhausted.lane_id,
        fallback_exhausted.symbol,
        fallback_exhausted.side,
        fallback_exhausted.ref_price,
    ) == (
        "ALPACA_PA3",
        "L3_AVWAP_TIGHT_LOCK",
        "NVDS",
        "LONG",
        D("23"),
    )
    farm.ibkr.rate_budget = saved_ibkr_budget
    del rows["NVDS"]
    assert route(False) is None  # never price the hedge at its underlying


@pytest.mark.parametrize(
    ("underlying", "long_etf", "short_etf"),
    [
        ("SOXX", "SOXL", "SOXS"),
        ("NVDA", "NVDL", "NVDS"),
        ("TSLA", "TSLL", "TSLQ"),
    ],
)
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_proxy_uses_target_market_and_calibration(farm, underlying, long_etf, short_etf, side):
    proxy = long_etf if side == "LONG" else short_etf
    row = {"last_price": 30, "natr_pct": "0.025", "min_trailing_pct": "0.008"}
    req: dict[str, Any] = dict(
        symbol=underlying, side=side, session="RTH", signal=signal(underlying, side=side)
    )
    assert resolve_lane_entry_plan(farm.lanes, **req, market_rows={underlying: row}) is None
    plan = resolve_lane_entry_plan(farm.lanes, **req, market_rows={proxy: row})
    assert plan is not None
    assert (plan.symbol, plan.side, plan.ref_price) == (proxy, "LONG", D("30"))
    assert plan.account == ("ALPACA_PA1" if side == "LONG" else "ALPACA_PA3")
    resolution = plan.auto_leverage
    assert resolution is not None
    assert resolution.leverage_stage == "STAGE1_ETF_PROXY"
    spec = engine.compute_non_noise_min_trail_spec(
        symbol=proxy,
        side="LONG",
        entry_price=plan.limit_price,
        session="RTH",
        natr_pct=row["natr_pct"],
        calibrated_min_trailing_pct=row["min_trailing_pct"],
        archetype=plan.archetype,
        venue_profile=farm.lanes[plan.account].venue_profile,
    )
    assert resolution.base_trailing_pct == spec["non_noise_min_trail_pct"]
    assert plan.min_trailing_pct == min(
        risk.MAX_STOP_LOSS_PCT,
        resolution.base_trailing_pct * resolution.leverage_factor,
    )
    assert 0 < (plan.limit_price - plan.stop_price) / plan.limit_price <= risk.MAX_STOP_LOSS_PCT


@pytest.mark.parametrize(
    ("conditions", "cap"),
    [
        ({}, "2"),
        ({"crash_detected": True}, "0.5"),
        ({"macro_regime": -1}, "0.5"),
        ({"stress_vix_level": 25}, "1"),
        ({"stress_vix_level": 30}, "0.5"),
    ],
)
def test_vol_target_reaches_the_guarded_order(farm, conditions, cap):
    sig = signal("IBM", **conditions)
    rows = {"IBM": {"last_price": 50, "natr_pct": "0.022", "min_trailing_pct": "0.002"}}
    plan = resolve_lane_entry_plan(
        farm.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows=rows,
        signal=sig,
        symbol_lock=farm.symbol_lock,
    )
    assert plan is not None and plan.auto_leverage is not None
    assert (plan.account, plan.lane_id) == ("ALPACA_PA2", "L2_STRUCTURAL_TREND")
    assert plan.auto_leverage.leverage_factor == D(cap)
    lane = farm.lanes[plan.account]
    assert not lane.rate_budget._timestamps  # planning is not a broker mutation
    receipt = lane.submit_guarded_entry(
        symbol="IBM",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        entry_plan=plan,
    )
    assert receipt is not None
    assert receipt["qty"] == plan.qty == plan.auto_leverage.sized_shares
    if not conditions:
        assert D(plan.qty) * plan.limit_price > lane.start_equity * lane.profile["max_notional_pct"]
    req = lane.trading_client.submitted_requests[0]
    assert D(str(req.stop_loss.stop_price)) == plan.stop_price
    assert len(lane.rate_budget._timestamps) == 1
    assert (
        resolve_lane_entry_plan(
            {"ALPACA_PA1": farm.lanes["ALPACA_PA1"]},
            symbol="IBM",
            side="LONG",
            session="RTH",
            market_rows=rows,
            signal=sig,
            symbol_lock=farm.symbol_lock,
        )
        is None
    )


def test_exit_slots_and_daily_fuse_are_never_entries(farm):
    lane = farm.lanes["ALPACA_PA1"]
    lane.rate_budget = risk.ProtectiveExitRateBudget(10)
    req: dict[str, Any] = dict(
        symbol="SOXX",
        side="LONG",
        session="RTH",
        market_rows={"SOXL": {"last_price": 80, "natr_pct": "0.022"}},
        signal=signal("SOXX"),
        now_s=5,
    )
    for _ in range(9):
        assert lane.rate_budget.try_consume(5, is_exit=False)
    fallback = resolve_lane_entry_plan(farm.lanes, **req)
    assert fallback is not None and fallback.account == "ALPACA_PA2"
    assert lane.rate_budget.try_consume(5, is_exit=True)
    for ln in farm.lanes.values():
        assert not ln.breaker.update(realized_pnl=D("-1500"))
        assert ln.breaker.tripped is True
        assert ln.is_under_paper_breaker_override is True
    override_plan = resolve_lane_entry_plan(farm.lanes, **req)
    assert override_plan is not None and override_plan.account == "ALPACA_PA2"
    # Strict fail-closed rejecting control: PAPER account gates hard-block entries across all lanes.
    for ln in farm.lanes.values():
        ln._account_entries_gated = True
    assert resolve_lane_entry_plan(farm.lanes, **req) is None


def test_live_tier_one_cannot_consume_paper_plans(farm, tmp_path):
    req: dict[str, Any] = dict(
        symbol="IBM", side="LONG", session="RTH", market_rows={"IBM": {"last_price": 70}}
    )
    plan = resolve_lane_entry_plan(farm.lanes, **req)
    for flags in ({"live_execution_enabled": True}, {"paper_only": False}):
        with pytest.raises(PermissionError):
            resolve_lane_entry_plan(farm.lanes, **req, **flags)
    live = _live_lane(tmp_path / "live")
    with pytest.raises(PermissionError):
        resolve_lane_entry_plan({live.account: live}, **req)
    with pytest.raises(PermissionError):
        live.submit_guarded_entry(symbol="IBM", side="LONG", ref_price=D("70"), entry_plan=plan)
    assert live.entry_hold_reason("AUTONOMOUS_ENTRY") is not None
    assert not live.symbol_lock.snapshot()


def test_flat_first_then_inverse_admission_and_cooldown(farm, tmp_path):
    now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    guard = _make_closed_or_open_guard(farm, symbol="NVDA", now_utc=now)
    guard.strategy_assignment = resolve_lane_entry_plan(
        farm.lanes,
        symbol="NVDA",
        side="LONG",
        session="RTH",
        market_rows={"NVDA": {"last_price": 140}},
        archetype="VCP_BREAKOUT",
    )
    positions = {acct: {} for acct in farm.lanes}
    pending, cooldowns = {}, {}
    args: dict[str, Any] = dict(
        prev_guards={"NVDA": guard},
        active_guards={},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=now,
    )
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm, positions={"ALPACA_PA1": {}}, **args
    )
    assert not pending and not cooldowns
    execution.reconcile_closed_guards_for_reverse_and_reentry(farm, positions=positions, **args)
    cd = cooldowns["NVDA"]
    assert not cd.is_ready(now + timedelta(seconds=29))
    assert cd.is_ready(now + timedelta(seconds=30))
    assert pending["NVDS"].flatten_first
    farm.lanes["ALPACA_PA3"].trading_client.overnight_symbols.add("NVDS")
    quotes = _FakeDataClient({"NVDS": (24.99, 25.01)})
    quotes.now_override = now
    guards = {}
    admitted = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=quotes,
        trade=SimpleNamespace(symbol="NVDS", price=25, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert admitted == (True, "AUTO_REVERSE_DISPATCHED")
    assert guards["NVDS"].strategy_assignment.account == "ALPACA_PA3"
    assert not pending


def test_ibkr_reverse_is_only_a_plan_and_loses_preference_when_gateway_drops(
    farm, tmp_path, monkeypatch
):
    now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    monkeypatch.setattr(paper_farm, "datetime", _anchored_datetime_cls(now))
    broker = farm.lanes["ALPACA_PA1"].trading_client
    broker.overnight_symbols.add("NVDA")
    broker.etb_symbols.add("NVDA")
    farm.ibkr.write_status(gateway_ready=True, equity=100000.0)
    guard = _make_closed_or_open_guard(farm, symbol="NVDA", now_utc=now)
    pending, cooldowns = {}, {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={k: {} for k in farm.lanes},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=now,
    )
    quotes = _FakeDataClient({"NVDA": (139.99, 140.01)})
    quotes.now_override = now
    args: dict[str, Any] = dict(
        farm=farm,
        manifest_dir=tmp_path,
        data=quotes,
        guards={},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        feed=DataFeed.BOATS,
        trade=SimpleNamespace(symbol="NVDA", price=140, timestamp=now),
        now_utc=now,
    )
    assert execution.admit_pending_reverse_on_tick(**args) == (False, "IBKR_SUBMITTER_UNARMED")
    plan = pending["NVDA"].strategy_assignment
    assert (plan.account, plan.symbol, plan.side) == (IBKR_PAPER_ACCOUNT, "NVDA", "SHORT")
    assert args["guards"] == {} and farm.symbol_lock.snapshot() == {}
    assert not broker.submitted_requests
    calls_after_first = len(getattr(broker, "submitted_requests", []))
    get_acct_calls = [0]
    orig_get_acct = broker.get_account

    def _counting_get_account():
        get_acct_calls[0] += 1
        return orig_get_acct()

    broker.get_account = _counting_get_account
    assert execution.admit_pending_reverse_on_tick(**args) == (False, "IBKR_SUBMITTER_UNARMED")
    assert get_acct_calls[0] == 0 and calls_after_first == 0
    # Identity-free or expired IBKR status falls back immediately to Alpaca inverse hedge.
    farm.ibkr.status_path.write_text(json.dumps({"ready": True}))
    assert not farm.ibkr.is_gateway_ready(now_utc=now)
    assert execution.admit_pending_reverse_on_tick(**args) == (False, "REROUTED_TO_NVDS")
    assert pending["NVDS"].strategy_assignment is None


def test_scanner_proxy_submission_and_execution_report(farm, tmp_path, monkeypatch):
    now = datetime.now(UTC).isoformat()
    source = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "side": "BUY",
        "session": "RTH",
        "bar_close_utc": now,
        "extreme_mover_eligible": True,
        "last_price": 500,
        "natr_pct": 0.022,
    }
    proxy = {
        "symbol": "NVDL",
        "session": "RTH",
        "bar_close_utc": now,
        "natr_pct": 0.024,
        "min_trailing_pct": 0.003,
        "last_price": 25,
        "extreme_mover_eligible": False,
    }
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {
                    "regime": 1,
                    "vix_available": True,
                    "vix_proxy_daily_pct": 0.5,
                    "stress_vix_level": 18,
                },
                "entries": [source, proxy],
            }
        )
    )
    (tmp_path / "conviction_potential_universe.json").write_text(
        conviction.rank_conviction_universe(
            [
                signal(
                    "NVDA",
                    as_of_ns=min(
                        conviction.PREWALL_CUTOFF_UTC_NS,
                        int(datetime.fromisoformat(now).timestamp()) * 1_000_000_000,
                    ),
                )
            ],
            scanner_entries=[source, proxy],
        ).model_dump_json()
    )
    stop, subscribed = threading.Event(), threading.Event()

    class Stream:
        def __init__(self, *_args, feed):
            self.feed = feed

        def subscribe_trades(self, callback, *symbols):
            self.callback = callback
            if self.feed == DataFeed.SIP and "NVDL" in symbols:
                subscribed.set()

        def run(self):
            if self.feed == DataFeed.SIP:
                assert subscribed.wait(15)
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="NVDL", price=25, timestamp=datetime.now(UTC))
                    )
                )
                stop.set()
            assert stop.wait(15)

        def stop(self):
            stop.set()

    monkeypatch.setattr(execution, "STEADY_STATE_REPORT_INTERVAL_SECS", 0.0)
    monkeypatch.setattr(execution, "StockDataStream", Stream)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(farm, "trade_update_streams", lambda: {})
    monkeypatch.setattr(engine, "classify_us_equity_session_et", lambda _: "RTH")
    quotes = _FakeDataClient({"NVDL": (24.99, 25.01)})
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=quotes)
    )
    publisher = Mock(spec=execution.ValkeyExecutionPublisher)
    execution.run_execution(tmp_path, stop=stop, valkey_publisher=publisher)
    assert any(
        "NVDL" in call.args[0]["paper_lane_assignments"]["candidates"]
        for call in publisher.publish.call_args_list
    )
    status = json.loads((tmp_path / "paper_farm_execution_status.json").read_text())
    plan = status["paper_lane_assignments"]["positions"]["NVDL"]
    assert (plan["source_symbol"], plan["account"], plan["lane_id"]) == (
        "NVDA",
        "ALPACA_PA1",
        "L1_ORB_BURST",
    )
    assert D(plan["ref_price"]) == D("25.01")
    assert D(plan["min_trailing_pct"]) == D("0.006")
    (pos,) = status["active_positions"]
    assert pos["auto_leverage"]["resolved_symbol"] == "NVDL"
    (req,) = farm.lanes["ALPACA_PA1"].trading_client.submitted_requests
    assert (req.symbol, int(req.qty), D(str(req.stop_loss.stop_price))) == (
        "NVDL",
        plan["qty"],
        D(plan["stop_price"]),
    )


def test_scanner_proxy_submission_survives_forced_stop_coverage_reconcile(
    tmp_path, farm, monkeypatch, caplog
):
    now = datetime.now(UTC).isoformat()
    source = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "side": "BUY",
        "session": "RTH",
        "bar_close_utc": now,
        "extreme_mover_eligible": True,
        "last_price": 500,
        "natr_pct": 0.022,
    }
    proxy = {
        "symbol": "NVDL",
        "session": "RTH",
        "bar_close_utc": now,
        "natr_pct": 0.024,
        "min_trailing_pct": 0.003,
        "last_price": 25,
        "extreme_mover_eligible": False,
    }
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {
                    "regime": 1,
                    "vix_available": True,
                    "vix_proxy_daily_pct": 0.5,
                    "stress_vix_level": 18,
                },
                "entries": [source, proxy],
            }
        )
    )
    (tmp_path / "conviction_potential_universe.json").write_text(
        conviction.rank_conviction_universe(
            [
                signal(
                    "NVDA",
                    as_of_ns=min(
                        conviction.PREWALL_CUTOFF_UTC_NS,
                        int(datetime.fromisoformat(now).timestamp()) * 1_000_000_000,
                    ),
                )
            ],
            scanner_entries=[source, proxy],
        ).model_dump_json()
    )
    stop, subscribed = threading.Event(), threading.Event()
    entry_done, reconciled_after_entry = threading.Event(), threading.Event()
    orig_ensure = execution.ensure_native_protective_stops

    def _wrapped_ensure(*args: Any, **kwargs: Any) -> Any:
        result = orig_ensure(*args, **kwargs)
        snapshots = kwargs.get("snapshots") or {}
        pa1_positions, _ = snapshots.get("ALPACA_PA1", ([], []))
        if entry_done.is_set() and any(
            getattr(pos, "symbol", None) == "NVDL" for pos in pa1_positions
        ):
            reconciled_after_entry.set()
        return result

    class Stream:
        def __init__(self, *_args, feed):
            self.feed = feed

        def subscribe_trades(self, callback, *symbols):
            self.callback = callback
            if self.feed == DataFeed.SIP and "NVDL" in symbols:
                subscribed.set()

        def run(self):
            if self.feed == DataFeed.SIP:
                assert subscribed.wait(15)
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="NVDL", price=25, timestamp=datetime.now(UTC))
                    )
                )
                entry_done.set()
                assert reconciled_after_entry.wait(10)
                stop.set()
            assert stop.wait(15)

        def stop(self):
            stop.set()

    monkeypatch.setattr(execution, "STEADY_STATE_REPORT_INTERVAL_SECS", 0.0)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0.0)
    monkeypatch.setattr(execution, "ensure_native_protective_stops", _wrapped_ensure)
    monkeypatch.setattr(execution, "StockDataStream", Stream)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(farm, "trade_update_streams", lambda: {})
    monkeypatch.setattr(engine, "classify_us_equity_session_et", lambda _: "RTH")
    quotes = _FakeDataClient({"NVDL": (24.99, 25.01)})
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=quotes)
    )
    publisher = Mock(spec=execution.ValkeyExecutionPublisher)
    with caplog.at_level(logging.WARNING, logger="tier0_sota.live.execution"):
        execution.run_execution(tmp_path, stop=stop, valkey_publisher=publisher)

    assert reconciled_after_entry.is_set()
    assert "Entries held:" not in caplog.text
    status = json.loads((tmp_path / "paper_farm_execution_status.json").read_text())
    plan = status["paper_lane_assignments"]["positions"]["NVDL"]
    (pos,) = status["active_positions"]
    assert pos["auto_leverage"]["resolved_symbol"] == "NVDL"
    (req,) = farm.lanes["ALPACA_PA1"].trading_client.submitted_requests
    assert (req.symbol, int(req.qty), D(str(req.stop_loss.stop_price))) == (
        "NVDL",
        plan["qty"],
        D(plan["stop_price"]),
    )


def test_alpaca_overnight_enforces_session_notional_scale(farm):
    soxl = resolve_lane_entry_plan(
        farm.lanes,
        symbol="SOXX",
        side="LONG",
        session="OVERNIGHT",
        market_rows={"SOXL": {"last_price": 40, "natr_pct": "0.025", "min_trailing_pct": "0.008"}},
        signal=signal("SOXX", session="OVERNIGHT"),
    )
    assert soxl is not None
    lane_cap = (
        farm.lanes[soxl.account].start_equity
        * farm.lanes[soxl.account].profile["max_notional_pct"]
        * D("0.35")
    )
    assert D(soxl.qty) * soxl.limit_price <= lane_cap

    ibm = resolve_lane_entry_plan(
        farm.lanes,
        symbol="IBM",
        side="LONG",
        session="OVERNIGHT",
        market_rows={"IBM": {"last_price": 50, "natr_pct": "0.022", "min_trailing_pct": "0.002"}},
        signal=signal("IBM", session="OVERNIGHT"),
    )
    assert ibm is not None
    assert ibm.auto_leverage is not None
    ibm_cap = (
        farm.lanes[ibm.account].start_equity
        * min(
            D("1"),
            farm.lanes[ibm.account].profile["max_notional_pct"] * ibm.auto_leverage.leverage_factor,
        )
        * D("0.35")
    )
    assert D(ibm.qty) * ibm.limit_price <= ibm_cap
    assert (
        D(ibm.qty) * ibm.limit_price
        < farm.lanes[ibm.account].start_equity
        * farm.lanes[ibm.account].profile["max_notional_pct"]
        * ibm.auto_leverage.leverage_factor
    )


def test_scanner_vix_stress_and_unranked_signal_strip(farm):
    now_iso = datetime.now(UTC).isoformat()
    base_entry = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "IBM",
        "side": "BUY",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "last_price": 50,
        "natr_pct": 0.022,
        "conviction_signal": signal("IBM").model_dump(mode="json"),
        "conviction_leverage_ceiling": "2.0",
    }
    doc_missing = {
        "generated_at_utc": now_iso,
        "macro_regime": {"regime": 1, "vix_available": False, "vix_proxy_daily_pct": None},
        "entries": [base_entry],
    }
    rows_missing = _paper_scanner_rows(doc_missing, {})
    assert "conviction_signal" not in rows_missing["IBM"]
    assert rows_missing["IBM"]["stress_vix_level"] >= D("25")
    plan_missing = farm.route_situations(
        rows_missing["IBM"], rows_missing, macro_regime=1, session="RTH"
    )
    assert plan_missing is not None and plan_missing.auto_leverage is None

    doc_spike = {
        "generated_at_utc": now_iso,
        "macro_regime": {"regime": 1, "vix_available": True, "vix_proxy_daily_pct": 16.0},
        "entries": [
            {"symbol": "IBM", "side": "BUY", "session": "RTH", "last_price": 50, "natr_pct": 0.022}
        ],
    }
    assert _paper_scanner_rows(doc_spike, {})["IBM"]["stress_vix_level"] == D("30")


@pytest.mark.parametrize("sym", ["TSLQ", "TECS", "TZA", "MSTZ"])
def test_inverse_proxy_bear_holds_and_bull_flattens(farm, sym):
    guard = _make_closed_or_open_guard(farm, symbol=sym, side="LONG", account="ALPACA_PA3")
    assert not execution.guard_should_flatten_for_flip(
        guard, market_regime=-1, rows={}, session="RTH"
    )
    assert execution.guard_should_flatten_for_flip(guard, market_regime=1, rows={}, session="RTH")


def test_restore_guards_preserves_ordinary_paper_min_trailing(farm):
    lane = farm.lanes["ALPACA_PA2"]
    plan = resolve_lane_entry_plan(
        farm.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": {"last_price": 50, "natr_pct": "0.022", "min_trailing_pct": "0.003"}},
        archetype="VCP",
    )
    assert plan is not None and plan.auto_leverage is None
    rec = lane.submit_guarded_entry(
        symbol="IBM",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        entry_plan=plan,
    )
    assert rec is not None
    restored = execution.restore_guards(farm, {"ALPACA_PA2": {}})
    guard = restored["IBM"]
    assert guard.strategy_assignment is not None
    assert guard.strategy_assignment.min_trailing_pct == D("0.003000")
    assert guard._effective_non_noise_min_trail_pct(
        "RTH", D("50"), guard._trail_spec("RTH", D("50"))
    ) == D("0.006600")


def test_inverse_reverse_uses_target_natr_and_spread(farm, tmp_path):
    now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    guard = _make_closed_or_open_guard(farm, symbol="NVDA", now_utc=now)
    guard.natr = D("0.045")
    positions = {acct: {} for acct in farm.lanes}
    pending, cooldowns = {}, {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions=positions,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=now,
    )
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    {"symbol": "NVDA", "natr_pct": 0.045, "prior_close": 140.0},
                    {"symbol": "NVDS", "natr_pct": 0.012, "prior_close": 25.0},
                ]
            }
        )
    )
    for ln in farm.lanes.values():
        ln.trading_client.overnight_symbols.add("NVDS")
    quotes = _FakeDataClient({"NVDS": (24.97, 25.03)})
    quotes.now_override = now
    guards: dict[str, Any] = {}
    ok, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=quotes,
        trade=SimpleNamespace(symbol="NVDS", price=25.0, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert (ok, reason) == (True, "AUTO_REVERSE_DISPATCHED")
    assert guards["NVDS"].strategy_assignment.natr_pct == D("0.012")
    assert guards["NVDS"].natr == D("0.012")
    assert guards["NVDS"].spread_bps > D("20")


def test_route_situations_unmasks_potential_category_from_generic_setup(farm):
    rows = {"IBM": {"symbol": "IBM", "last_price": 50, "natr_pct": "0.012"}}
    item = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "IBM",
        "side": "BUY",
        "setup_archetype": "EXTREME_REVERSAL",
        "potential_category": "VCP_STAGE2_BREAKOUT",
        "natr_pct": "0.012",
        "last_price": 50,
    }
    plan = farm.route_situations(item, rows, macro_regime=1, session="RTH")
    assert plan is not None and plan.account == "ALPACA_PA2"
    assert plan.archetype == "VCP_STAGE2_BREAKOUT"


def test_cooldown_dict_and_guard_reverse_trigger_px_telemetry(farm):
    now = datetime.now(UTC)
    cd = execution.RapidReentryCooldown(
        symbol="SOXL",
        closed_side="LONG",
        closed_at_utc=now.isoformat(),
        reentry_eligible_after_utc=(now + timedelta(seconds=60)).isoformat(),
        source_client_id="cid-1",
        account="ALPACA_PA3",
    )
    mid = cd.to_dict(now_utc=now + timedelta(seconds=45))
    assert mid["reentry_eligible"] is False
    assert mid["cooldown_remaining_secs"] == 15.0
    ready = cd.to_dict(now_utc=now + timedelta(seconds=60))
    assert ready["reentry_eligible"] is True
    assert ready["cooldown_remaining_secs"] == 0.0

    guard = _make_closed_or_open_guard(farm, symbol="SOXL", now_utc=now)
    snap_armed = guard.to_position_snapshot("OVERNIGHT")
    assert snap_armed["reverse_trigger_px"] is not None
    guard.reverse_candidate = None
    snap_projected = guard.to_position_snapshot("OVERNIGHT")
    assert snap_projected["reverse_trigger_px"] is not None
    assert snap_projected["reverse_trigger_px"] > snap_projected["entry_price"]


def test_paper_rotation_queue_and_hold_reason_detail_in_neutral_regime(farm, tmp_path, monkeypatch):
    now = datetime.now(UTC)
    now_iso = now.isoformat()
    farm.ibkr.write_status(gateway_ready=True, equity=250000.0)
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "macro_regime": {"regime": 0, "vix_available": True, "vix_proxy_daily_pct": -1.0},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "MUU",
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "bar_close_utc": now_iso,
                        "extreme_mover_eligible": True,
                        "last_price": 11.6,
                        "natr_pct": 0.0024,
                        "rvol_normalized": 3.44,
                        "peak_confirmed": False,
                    },
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "TSLA",
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "bar_close_utc": now_iso,
                        "extreme_mover_eligible": True,
                        "last_price": 405.2,
                        "natr_pct": 0.0006,
                        "rvol_normalized": 2.71,
                        "peak_confirmed": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "borrow_source": "alpaca_paper_asset",
                        "setup_archetype": "PEAK_REVERSAL",
                        "potential_category": "PARABOLIC_PEAK_REVERSAL",
                    },
                    {
                        "symbol": "SOXS",
                        "side": "SELL",
                        "session": "OVERNIGHT",
                        "bar_close_utc": now_iso,
                        "extreme_mover_eligible": False,
                        "last_price": 50.6,
                        "natr_pct": 0.003,
                        "rvol_normalized": 1.14,
                    },
                ],
            }
        )
    )
    stop, published = threading.Event(), threading.Event()

    class _ImmediateStream:
        def __init__(self, *_args, feed):
            self.feed = feed

        def subscribe_trades(self, *_args):
            return None

        def run(self):
            assert stop.wait(15)

        def stop(self):
            stop.set()

    publisher = Mock(spec=execution.ValkeyExecutionPublisher)

    def _on_publish(payload):
        if payload.get("next_mover_rotation_queue"):
            published.set()
            stop.set()

    publisher.publish.side_effect = _on_publish

    monkeypatch.setattr(execution, "STEADY_STATE_REPORT_INTERVAL_SECS", 0.0)
    monkeypatch.setattr(execution, "StockDataStream", _ImmediateStream)
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(farm, "trade_update_streams", lambda: {})
    monkeypatch.setattr(engine, "classify_us_equity_session_et", lambda _: "OVERNIGHT")
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda: SimpleNamespace(data_client=_FakeDataClient({})),
    )
    execution.run_execution(tmp_path, stop=stop, valkey_publisher=publisher)
    assert published.is_set()
    status = json.loads((tmp_path / "paper_farm_execution_status.json").read_text())
    assert "entry_holds" not in status
    queue = {row["symbol"]: row for row in status["next_mover_rotation_queue"]}
    assert queue["MUU"]["hold_reason"] == "MACRO_REGIME_NEUTRAL"
    assert queue["MUU"]["actionable_now"] is False
    assert queue["TSLA"]["hold_reason"] == "IBKR_SUBMITTER_UNARMED"
    assert queue["TSLA"]["target_account"] == IBKR_PAPER_ACCOUNT
    assert queue["SOXS"]["hold_reason"] == "NOT_ELIGIBLE"
    assert status["hold_reason_detail"]["MUU"]["reason"] == "MACRO_REGIME_NEUTRAL"
    assert status["hold_reason_detail"]["TSLA"]["reason"] == "IBKR_SUBMITTER_UNARMED"


def test_live_scanner_never_bypasses_tier3_via_historical_owner_adopted_lineage(
    tmp_path, monkeypatch
):
    from tests.test_live_tiers import LIVE_TIERED_VENUE_ID, _live_sim

    from tier0_sota.live.paper_farm import (
        AlpacaLiveVenueCoordinator,
        _ensure_entry_decisions_table,
        open_bounded_duckdb,
    )

    shared_dir = tmp_path / "shared"
    live_dir = tmp_path / "live"
    shared_dir.mkdir(parents=True)
    now = datetime.now(UTC)
    now_iso = now.isoformat()
    (shared_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "duckdb_tca_rows": 12,
                "parity_within_2x_envelope": True,
            }
        )
    )
    (shared_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "macro_regime": {"regime": 1, "vix_available": True, "vix_proxy_daily_pct": -1.0},
                "entries": [
                    {
                        "symbol": sym,
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "bar_close_utc": now_iso,
                        **MOVER_ADMISSION_EVIDENCE,
                        "extreme_mover_eligible": True,
                        "last_price": px,
                        "natr_pct": 0.002,
                        "rvol_normalized": 3.5,
                    }
                    for sym, px in (("ANT", 95.0), ("MU", 675.0), ("SOXS", 50.0))
                ],
            }
        )
    )
    sim = _live_sim(session="OVERNIGHT")
    stop, published = threading.Event(), threading.Event()

    class _NoopStream:
        def subscribe_trades(self, *_args):
            return None

        def run(self):
            assert stop.wait(15)

        def stop(self):
            stop.set()

    farm = AlpacaLiveVenueCoordinator(
        live_dir,
        trading_client=sim,
        data_client=_FakeDataClient({}),
        autonomous_opt_in=False,
        market_streams={DataFeed.SIP: _NoopStream(), DataFeed.BOATS: _NoopStream()},
    )
    live = farm.lanes["ALPACA_LIVE1"]
    live.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(live.duckdb_path) as db:
        _ensure_entry_decisions_table(db)
        for sym, px in (("ANT", 93.0), ("MU", 670.0)):
            db.execute(
                "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, "
                "decision_price, arrival_price, session, origin, annual_rate, initial_stop, "
                "natr_pct, entry_authority, closed_at) "
                "VALUES (?, ?, 'LONG', ?, ?, 'OVERNIGHT', 'OWNER_ADOPTED_POSITION', "
                "0, ?, 0.002, 'OWNER_ADOPTED', now() - INTERVAL '2 minutes')",
                [f"adopted-{sym.lower()}", sym, px, px, px * 0.99],
            )
    assert execution._symbol_has_owner_lineage(live, "ANT") is True
    assert execution._symbol_has_owner_lineage(live, "MU") is True

    publisher = Mock(spec=execution.ValkeyExecutionPublisher)

    def _on_publish(payload):
        if payload.get("entry_holds"):
            published.set()
            stop.set()

    publisher.publish.side_effect = _on_publish

    monkeypatch.setattr(execution, "STEADY_STATE_REPORT_INTERVAL_SECS", 0.0)
    monkeypatch.setattr(execution.runner, "verify_live_environment", lambda: False, raising=False)
    monkeypatch.setattr(execution, "build_live_venue_coordinator", lambda *_a, **_kw: farm)
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "OVERNIGHT")
    monkeypatch.setattr(execution, "_measure_broker_clock_skew", lambda _b: None)

    execution.run_execution(
        live_dir,
        stop=stop,
        venue_profile=LIVE_TIERED_VENUE_ID,
        shared_dir=shared_dir,
        valkey_publisher=publisher,
    )
    assert published.is_set()
    assert sim.mutating_call_count == 0
    assert live.counters["orders_submitted"] == 0
    status = json.loads((live_dir / "paper_farm_execution_status.json").read_text())
    assert status["entry_holds"] == {
        "ANT": "HOLD_TIER_NOT_GRANTED",
        "MU": "HOLD_TIER_NOT_GRANTED",
        "SOXS": "HOLD_TIER_NOT_GRANTED",
    }
    assert status["live_execution_enabled"] is False


def test_overnight_422_crossed_price_synthetic_protection_does_not_hold_other_lanes(
    tmp_path, monkeypatch
):
    from tests.test_live_tiers import FaultInjectingAlpacaSim, _crossed_native_stop_error

    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES

    mono = 5_000.0
    monkeypatch.setattr(execution.time, "monotonic", lambda: mono)
    sims = {acct: FaultInjectingAlpacaSim(session="OVERNIGHT") for acct in ALPACA_LANE_PROFILES}
    sim = sims["ALPACA_PA1"]
    sim.set_asset("SNDK", attributes=["overnight_tradable"])
    sim.open_position("SNDK", 2898, "89.84")
    sim.set_price("SNDK", "90.20")
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    guards: dict[str, execution.Guard] = {}
    now = datetime(2026, 11, 10, 6, 0, tzinfo=UTC)
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="OVERNIGHT", now_utc=now
    )
    guard.stop = D("89.94")
    assert execution.drive_guard_price(guard, D("90.20"), "OVERNIGHT", trade_ts=now, now_utc=now)

    def refuse_attach(at_utc):
        sim.fail_next("submit_order", _crossed_native_stop_error())
        assert execution.ensure_native_protective_stops(
            farm, guards, session="OVERNIGHT", now_utc=at_utc
        ) == ["ALPACA_PA1:SNDK:STOP_AT_OR_THROUGH_BROKER_PRICE"]

    def _audit(sess: str, at_utc: datetime):
        pos = {a: {p.symbol: p for p in s.get_all_positions()} for a, s in sims.items()}
        return execution.build_lossless_coverage_record(
            farm, guards, pos, session=sess, now_utc=at_utc, last_feed_trade={}
        )

    refuse_attach(now)
    assert guard.next_stop_attach_mono == 0.0
    # The first eligible print makes the retry due even if a full grace period has elapsed.
    grace = execution.CROSSED_STOP_RETRY_GRACE_SECS
    mono += 2 * grace
    now += timedelta(seconds=2 * grace)
    assert execution.drive_guard_price(guard, D("90.20"), "OVERNIGHT", trade_ts=now, now_utc=now)
    first_retry_due = mono
    assert guard.next_stop_attach_mono == first_retry_due
    assert _audit("OVERNIGHT", now)["entry_hold_positions"] == []
    # Another fresh print cannot extend the grace for a missed retry.
    mono += grace + 0.5
    now += timedelta(seconds=grace + 0.5)
    assert execution.drive_guard_price(guard, D("90.20"), "OVERNIGHT", trade_ts=now, now_utc=now)
    assert guard.next_stop_attach_mono == first_retry_due
    assert _audit("OVERNIGHT", now)["entry_hold_positions"] == ["ALPACA_PA1:SNDK"]

    refuse_attach(now)
    assert guard.native_stop_waiting_for_price and guard.native_stop_crossed_price_backoff
    rec_wait = _audit("OVERNIGHT", now)
    assert rec_wait["all_shares_protected"] is True
    assert rec_wait["unprotected_shares_count"] == 0
    assert rec_wait["entry_hold_positions"] == []

    # Live print clears native_stop_waiting_for_price while backoff holds off retry -> still no gap
    mono += 1
    t1 = now + timedelta(seconds=1)
    assert execution.drive_guard_price(guard, D("90.25"), "OVERNIGHT", trade_ts=t1, now_utc=t1)
    assert not guard.native_stop_waiting_for_price
    assert _audit("OVERNIGHT", t1)["entry_hold_positions"] == []

    # Negative fail-closed boundaries: RTH, fault code, stale price, or unexcused missing stop hold
    assert _audit("RTH", t1)["entry_hold_positions"] == ["ALPACA_PA1:SNDK"]
    guard.protection_fault_code = "EXIT_LADDER_EXHAUSTED"
    assert _audit("OVERNIGHT", t1)["entry_hold_positions"] == ["ALPACA_PA1:SNDK"]
    guard.protection_fault_code = None
    guard.next_stop_attach_mono = 0.0
    assert _audit("OVERNIGHT", t1)["entry_hold_positions"] == ["ALPACA_PA1:SNDK"]
    guard._reset_stop_attach_backoff()
    assert not guard.native_stop_crossed_price_backoff


@pytest.mark.parametrize("cadence_secs", [2.0, 3.0])
def test_overnight_422_refusal_loop_never_flaps_the_entry_hold(tmp_path, monkeypatch, cadence_secs):
    """A refused-stop retry that is due but not yet sent must not hold entries for a cycle.

    The stop-coverage reconcile audits coverage first and retries the attach after, every
    2 s (3 s when the loop tick lands late). With a fresh print before each reconcile and the
    broker refusing every retry (HTTP 422, stop at or through its validation price), the
    position stays tick-supervised throughout and the entry hold must stay clear.
    """
    from tests.test_live_tiers import FaultInjectingAlpacaSim, _crossed_native_stop_error

    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES

    clock = {"mono": 5_000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock["mono"])
    sims = {acct: FaultInjectingAlpacaSim(session="OVERNIGHT") for acct in ALPACA_LANE_PROFILES}
    sim = sims["ALPACA_PA1"]
    sim.set_asset("SNDK", attributes=["overnight_tradable"])
    sim.open_position("SNDK", 2898, "89.84")
    sim.set_price("SNDK", "90.20")
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    guards: dict[str, execution.Guard] = {}
    start = datetime(2026, 11, 10, 6, 0, tzinfo=UTC)
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="OVERNIGHT", now_utc=start
    )
    guard.stop = D("89.94")
    err = _crossed_native_stop_error()

    def _print(at_utc, cycle):
        assert execution.drive_guard_price(
            guard, D("90.20") + D("0.01") * cycle, "OVERNIGHT", trade_ts=at_utc, now_utc=at_utc
        )

    def _held(at_utc, session="OVERNIGHT"):
        pos = {a: {p.symbol: p for p in s.get_all_positions()} for a, s in sims.items()}
        return execution.build_lossless_coverage_record(
            farm, guards, pos, session=session, now_utc=at_utc, last_feed_trade={}
        )["entry_hold_positions"]

    def _retry(at_utc):
        sim.fail_next("submit_order", err)
        return execution.ensure_native_protective_stops(
            farm, guards, session="OVERNIGHT", now_utc=at_utc
        )

    # The first attach is refused: from here on the stop is "refused, retry pending".
    _print(start, 0)
    assert _retry(start) == ["ALPACA_PA1:SNDK:STOP_AT_OR_THROUGH_BROKER_PRICE"]
    assert guard.stop_attach_fault_count == 1

    held_cycles: list[int] = []
    cycles = 45
    for cycle in range(1, cycles + 1):
        clock["mono"] += cadence_secs
        at_utc = start + timedelta(seconds=cadence_secs * cycle)
        _print(at_utc, cycle)  # clears "waiting for a print" before the audit
        if _held(at_utc):  # the audit of this reconcile
            held_cycles.append(cycle)
        _retry(at_utc)  # the attach retry of this reconcile, if it is due
    assert held_cycles == []
    # The retries really were sent and refused, with the backoff growing to its cap.
    assert guard.stop_attach_fault_count >= 6
    assert guard.native_stop_crossed_price_backoff is True
    assert guard.child is None  # every attach was refused: no native stop rests at the broker

    # Fail-closed boundaries. 1) The retry is overdue: the reconcile stopped sending it while
    # prints keep the tick supervision alive.
    at_utc = start + timedelta(seconds=cadence_secs * (cycles + 1))
    clock["mono"] = guard.next_stop_attach_mono + execution.CROSSED_STOP_RETRY_GRACE_SECS
    _print(at_utc, cycles + 1)
    assert not guard.native_stop_waiting_for_price
    assert _held(at_utc) == []
    clock["mono"] += 0.5
    assert _held(at_utc) == ["ALPACA_PA1:SNDK"]
    # 2) RTH never excuses a missing native stop, even with the retry pending.
    guard.next_stop_attach_mono = clock["mono"] + 60.0
    assert _held(at_utc) == []
    assert _held(at_utc, session="RTH") == ["ALPACA_PA1:SNDK"]
    # 3) The tick supervision went stale: nothing protects the position, pending retry or not.
    clock["mono"] = guard.last_price_mono + execution.SYNTHETIC_PRICE_AGE_MAX_SECS + 0.5
    guard.next_stop_attach_mono = clock["mono"] + 60.0
    assert _held(at_utc) == ["ALPACA_PA1:SNDK"]


def test_adverse_below_entry_cut_triggers_before_initial_stop_with_confirmation(tmp_path):
    """Guard cuts pre-BE losing trades past non_noise_min_trail_pct once confirmation holds."""
    from datetime import timedelta

    from tests.test_live_tiers import FaultInjectingAlpacaSim, _live_farm

    # Case 1: 3 consecutive adverse ticks below entry past non_noise_min_trail_pct (30 bps)
    # exit cleanly BEFORE initial stop ($98.00) while 1-tick noise bounce resets count.
    sim = FaultInjectingAlpacaSim(paper=False, session="RTH", auto_fill=True)
    sim.open_position("NVDA", 1, "100.00")
    sim.set_price("NVDA", "100.00")
    _farm, lane = _live_farm(tmp_path / "live-ticks", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        _farm,
        guards,
        session="RTH",
        movers_by_symbol={"NVDA": {"natr_pct": 0.010, "spread_bps": 4.0}},
        calibration_trails={"NVDA": Decimal("0.0030")},
    )
    assert guard.lock_tier == 0 and guard.stop == Decimal("98.50")

    # 1 adverse print below -0.30% does not fire alone; bounce back inside resets counter.
    sim.set_price("NVDA", "99.65")
    guard.on_price(D("99.65"), "RTH")
    assert guard.triggered is False and guard.adverse_below_entry_ticks == 1
    sim.set_price("NVDA", "99.85")
    guard.on_price(D("99.85"), "RTH")
    assert guard.triggered is False and guard.adverse_below_entry_ticks == 0

    # 3 consecutive adverse prints past non-noise floor trigger early adverse cut above $98.50.
    for px in ("99.65", "99.62", "99.60"):
        guard.last_exit_check = 0.0
        sim.set_price("NVDA", px)
        guard.on_price(D(px), "RTH")
    assert guard.triggered is True
    assert guard.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT"
    assert guard.adverse_below_entry_cut is True
    assert guard.adverse_cut_trigger_px == D("99.60")
    assert lane.counters["adverse_below_entry_cuts"] == 1
    # Next tick submits the RTH market exit after resting stop cancellation and reaches flat.
    guard.last_exit_check = 0.0
    guard.on_price(D("99.58"), "RTH")
    assert sim.inspect_position("NVDA") is None

    # Case 2: Opposing causal macro_regime (-1 on LONG) triggers on first confirmed print;
    # and once lock_tier >= 1 (fast_sell_armed), adverse_below_entry_cut does NOT fire.
    sim_reg = FaultInjectingAlpacaSim(paper=False, session="OVERNIGHT", auto_fill=True)
    sim_reg.set_asset("NVDA", attributes=["overnight_tradable"])
    sim_reg.open_position("NVDA", 1, "100.00")
    sim_reg.set_price("NVDA", "100.00")
    farm_reg, _lane_reg = _live_farm(tmp_path / "live-regime", sim_reg)
    guards_reg: dict[str, execution.Guard] = {}
    (guard_reg,) = execution.adopt_unmanaged_broker_positions(
        farm_reg,
        guards_reg,
        session="OVERNIGHT",
        movers_by_symbol={"NVDA": {"natr_pct": 0.010, "spread_bps": 4.0}},
        calibration_trails={"NVDA": Decimal("0.0030")},
    )
    execution.apply_regime_flip_policy(
        guards_reg,
        market_regime=-1,
        rows={},
        session="OVERNIGHT",
        generation_utc=sim_reg.now + timedelta(seconds=1),
    )
    assert guard_reg.adverse_macro_regime == -1
    sim_reg.set_price("NVDA", "99.60")
    guard_reg.on_price(D("99.60"), "OVERNIGHT")
    assert guard_reg.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT"
    assert guard_reg.adverse_below_entry_cut is True
    assert sim_reg.inspect_position("NVDA") is None

    # Guard with lock_tier >= 1 ignores _evaluate_adverse_below_entry_cut.
    guard_reg.triggered = False
    guard_reg.lock_tier = 1
    assert (
        guard_reg._evaluate_adverse_below_entry_cut(
            D("99.00"), D("100.00"), eff_lock_tier=1, filled=D("1")
        )
        is False
    )


def _attested_closing_slots(
    symbol: str,
    scan_id: str,
    bar_1m_close_utc: str = "2026-12-18T21:47:00+00:00",
    bar_5m_close_utc: str = "2026-12-18T21:45:00+00:00",
    vote: int = 1,
    exchange: str = "NASDAQ",
) -> dict[str, dict[str, Any]]:
    return {
        "1m": {
            "interval": "1m",
            "bar_state": "CLOSED",
            "bar_complete": True,
            "bar_close_utc": bar_1m_close_utc,
            "vote": vote,
            "finality_attested": True,
            "producer_finality": {
                "attested": True,
                "finality_source": "alpaca_stream_closed_bar",
                "symbol": symbol,
                "exchange": exchange,
                "interval": "1m",
                "bar_close_utc": bar_1m_close_utc,
                "scan_id": scan_id,
                "source_ref": f"alpaca_stream_closed_bar:{symbol}:1m:{bar_1m_close_utc}",
            },
        },
        "5m": {
            "interval": "5m",
            "bar_state": "CLOSED",
            "bar_complete": True,
            "bar_close_utc": bar_5m_close_utc,
            "vote": vote,
            "finality_attested": True,
            "producer_finality": {
                "attested": True,
                "finality_source": "alpaca_stream_closed_bar",
                "symbol": symbol,
                "exchange": exchange,
                "interval": "5m",
                "bar_close_utc": bar_5m_close_utc,
                "scan_id": scan_id,
                "source_ref": f"alpaca_stream_closed_bar:{symbol}:5m:{bar_5m_close_utc}",
            },
        },
    }


def _valid_nasdaq_ant_candidate(**overrides: Any) -> Any:
    from tier0_sota.live.ranking_contract import (
        DESIGNATED_CLOSING_INCENTIVE_LANE_ID,
        DESIGNATED_CLOSING_INCENTIVE_PAPER_ACCOUNT,
        RISK_KERNEL_SHA256,
        ClosingIncentiveEntryCandidate,
    )

    # Fri 2026-12-18 16:47:05 ET (21:47:05 UTC) — real NYSE AFTER_HOURS window.
    scan_id = (
        "e17dadbd3b60d27343776428cabb490c9f6a24a61dc8276072a37e81326230db@2026-12-18T21:47:03+00:00"
    )
    as_of_utc = "2026-12-18T21:47:05+00:00"
    base: dict[str, Any] = {
        "symbol": "ANT",
        "exchange": "NASDAQ",
        "side": "LONG",
        "designated_account": DESIGNATED_CLOSING_INCENTIVE_PAPER_ACCOUNT,
        "designated_lane_id": DESIGNATED_CLOSING_INCENTIVE_LANE_ID,
        "session_window": "AFTER_HOURS",
        "entry_price": D("153.52"),
        "market_cap_usd": D("45000000000"),
        "adv_usd": D("180000000"),
        "spread_bps": D("4.5"),
        "grand_rank": 16,
        "opportunity_quality_score": D("77.9"),
        "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
        "halted": False,
        "luld_paused": False,
        "ssr_active": False,
        "nbbo_verified": True,
        "disarmed": False,
        "h128_advisory_band": "CALM_FOLLOW_THROUGH",
        "h128_chase_excursion_bps": D("85"),
        "mtf_bar_slots": _attested_closing_slots("ANT", scan_id),
        "scan_id": scan_id,
        "as_of_utc": as_of_utc,
        "account_equity_usd": D("93893.12"),
        "unprotected_shares_count": 0,
        "extended_hours_protected_ratio": D("1.0"),
        "desired_stop_price": D("151.50"),
        "desired_take_profit_price": D("158.00"),
        "paper_only": True,
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "order_eligible": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
    }
    base.update(overrides)
    return ClosingIncentiveEntryCandidate(**base)


def test_large_cap_closing_incentive_admits_qualified_nasdaq_ant_on_pa2_only() -> None:
    from tier0_sota.live.ranking_contract import (
        CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA,
        RISK_KERNEL_SHA256,
        evaluate_large_cap_closing_incentive_entry,
    )

    decision = evaluate_large_cap_closing_incentive_entry(_valid_nasdaq_ant_candidate())
    assert decision.schema_version == CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA
    assert decision.admitted is True
    assert decision.blocking_reasons == ()
    assert decision.designated_account == "ALPACA_PA2"
    assert decision.designated_lane_id == "L2_STRUCTURAL_TREND"
    assert decision.canonical_symbol == "ANT"
    assert decision.exchange == "NASDAQ"
    assert decision.canonical_instrument_id == "NASDAQ:ANT"
    assert decision.paper_only is True
    assert decision.live_execution_enabled is False
    assert decision.semi_auto_confirmed is False
    assert decision.order_eligible is False
    assert decision.risk_kernel_sha256 == RISK_KERNEL_SHA256
    assert len(decision.decision_sha256) == 64

    prot = decision.protection
    assert prot is not None
    assert prot.protection_mode == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert prot.outside_rth is True
    assert prot.unprotected_shares_count == 0
    assert prot.extended_hours_protected_ratio == D("1.0")
    assert D("0") < prot.stop_loss_pct <= risk.MAX_STOP_LOSS_PCT
    assert prot.stop_price_rule612 == risk.quantize_rule_612(
        prot.stop_price_rule612, side="LONG", is_stop=True
    )
    assert prot.stop_limit_price_rule612 <= prot.stop_price_rule612
    assert prot.qty_shares == risk.size_position_by_risk(
        equity=D("93893.12"),
        entry_price=D("153.52"),
        stop_price=prot.stop_limit_price_rule612,
        risk_per_trade_pct=D("0.0050"),
        max_notional_pct=D("0.35"),
    )

    # Default stop (desired_stop_price=None) still yields valid collared stop-limit <= 2%.
    default_stop = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(desired_stop_price=None)
    )
    assert default_stop.admitted is True
    assert default_stop.protection is not None
    assert D("0") < default_stop.protection.stop_loss_pct <= risk.MAX_STOP_LOSS_PCT
    assert default_stop.protection.stop_limit_price_rule612 <= (
        default_stop.protection.stop_price_rule612
    )

    # Symmetric SHORT case with vote=-1 and valid collared stop-limit sizing.
    short_scan_id = (
        "e17dadbd3b60d27343776428cabb490c9f6a24a61dc8276072a37e81326230db@2026-12-18T21:47:03+00:00"
    )
    short_dec = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(
            side="SHORT",
            desired_stop_price=D("155.50"),
            desired_take_profit_price=D("149.00"),
            mtf_bar_slots=_attested_closing_slots("ANT", short_scan_id, vote=-1),
        )
    )
    assert short_dec.admitted is True
    assert short_dec.protection is not None
    assert short_dec.protection.stop_limit_price_rule612 >= short_dec.protection.stop_price_rule612
    assert D("0") < short_dec.protection.stop_loss_pct <= risk.MAX_STOP_LOSS_PCT
    assert short_dec.protection.qty_shares == risk.size_position_by_risk(
        equity=D("93893.12"),
        entry_price=D("153.52"),
        stop_price=short_dec.protection.stop_limit_price_rule612,
        risk_per_trade_pct=D("0.0050"),
        max_notional_pct=D("0.35"),
    )

    # Real MOC_IMBALANCE timestamp: Fri 2026-12-18 15:55:05 ET (20:55:05 UTC).
    moc_scan_id = (
        "e17dadbd3b60d27343776428cabb490c9f6a24a61dc8276072a37e81326230db@2026-12-18T20:55:03+00:00"
    )
    rth_close = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(
            session_window="MOC_IMBALANCE",
            scan_id=moc_scan_id,
            as_of_utc="2026-12-18T20:55:05+00:00",
            mtf_bar_slots=_attested_closing_slots(
                "ANT",
                moc_scan_id,
                bar_1m_close_utc="2026-12-18T20:55:00+00:00",
                bar_5m_close_utc="2026-12-18T20:55:00+00:00",
            ),
        )
    )
    assert rth_close.admitted is True
    assert rth_close.protection is not None
    assert rth_close.protection.protection_mode == "NATIVE_BRACKET_STOP"
    assert rth_close.protection.outside_rth is False

    # Forged session label during AFTER_HOURS fails closed.
    forged_moc = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(session_window="MOC_IMBALANCE")
    )
    assert forged_moc.admitted is False
    assert "SESSION_WINDOW_TIMESTAMP_MISMATCH" in forged_moc.blocking_reasons

    # Stop whose collared stop-limit breaches MAX_STOP_LOSS_PCT (2.00%) fails closed.
    over_collar = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(desired_stop_price=D("150.50"))
    )
    assert over_collar.admitted is False
    assert "COLLARED_STOP_LIMIT_EXCEEDS_MAX_LOSS" in over_collar.blocking_reasons


@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        ({"designated_account": "ALPACA_PA1"}, "DESIGNATED_ACCOUNT_MISMATCH"),
        ({"designated_account": "ALPACA_PA3"}, "DESIGNATED_ACCOUNT_MISMATCH"),
        ({"designated_account": "IBKR_DU_4002"}, "DESIGNATED_ACCOUNT_MISMATCH"),
        ({"designated_account": "ALPACA_LIVE1"}, "FORBIDDEN_LIVE_OR_FUNDED_LANE_TOKEN"),
        ({"designated_lane_id": "L1_ORB_BURST"}, "DESIGNATED_LANE_ID_MISMATCH"),
        ({"paper_only": False}, "PAPER_ONLY_REQUIRED"),
        ({"live_execution_enabled": True}, "LIVE_EXECUTION_FORBIDDEN"),
        ({"semi_auto_confirmed": True}, "SEMI_AUTO_CONFIRMED_MUST_BE_FALSE"),
        ({"order_eligible": True}, "ORDER_ELIGIBLE_MUST_BE_FALSE"),
        ({"risk_kernel_sha256": "0" * 64}, "RISK_KERNEL_SHA256_MISMATCH"),
        ({"unprotected_shares_count": 1}, "UNPROTECTED_SHARES_NONZERO"),
        ({"extended_hours_protected_ratio": D("0.99")}, "EXTENDED_HOURS_PROTECTION_INCOMPLETE"),
    ],
)
def test_large_cap_closing_incentive_rejects_wrong_lanes_live_flags_and_risk_sha(
    overrides: dict[str, Any], expected_reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.live.ranking_contract import evaluate_large_cap_closing_incentive_entry

    if expected_reason == "RISK_KERNEL_SHA256_MISMATCH":

        def _forbid_risk_call(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("risk kernel must not execute on SHA mismatch")

        monkeypatch.setattr(risk, "quantize_rule_612", _forbid_risk_call)

    decision = evaluate_large_cap_closing_incentive_entry(_valid_nasdaq_ant_candidate(**overrides))
    assert decision.admitted is False
    assert decision.protection is None
    assert expected_reason in decision.blocking_reasons


def test_large_cap_closing_incentive_enforces_liquidity_rule612_halt_finality_and_h128_collar() -> (
    None
):
    from tier0_sota.live.ranking_contract import evaluate_large_cap_closing_incentive_entry

    cases: list[tuple[dict[str, Any], str]] = [
        ({"entry_price": D("4.50")}, "PRICE_BELOW_LARGE_CAP_FLOOR"),
        ({"entry_price": D("153.525")}, "ENTRY_PRICE_OFF_RULE_612_GRID"),
        ({"adv_usd": D("5000000")}, "ADV_BELOW_LIQUIDITY_FLOOR"),
        ({"market_cap_usd": D("2000000000")}, "MARKET_CAP_BELOW_LARGE_CAP_FLOOR"),
        ({"spread_bps": D("25")}, "SPREAD_ABOVE_MAX_BPS"),
        ({"symbol_quality_tier": "TIER_4_MICRO_ILLIQUID"}, "SYMBOL_QUALITY_TIER_INELIGIBLE"),
        ({"halted": True}, "SYMBOL_HALTED_OR_LULD_PAUSED"),
        ({"luld_paused": True}, "SYMBOL_HALTED_OR_LULD_PAUSED"),
        ({"disarmed": True}, "SYMBOL_DISARMED"),
        (
            {"side": "SHORT", "ssr_active": True, "nbbo_verified": False},
            "SSR_SHORT_NBBO_UNVERIFIED",
        ),
        ({"session_window": "RTH"}, "SESSION_OUTSIDE_CLOSING_INCENTIVE_WINDOW"),
        ({"grand_rank": 30}, "GRAND_RANK_OUT_OF_BOUNDS"),
        ({"opportunity_quality_score": D("68.0")}, "OPPORTUNITY_QUALITY_BELOW_FLOOR"),
        ({"h128_advisory_band": "CLIMAX_EXHAUSTION"}, "H128_ANTI_CHASE_COLLAR_BREACH"),
        ({"h128_advisory_band": ""}, "H128_ANTI_CHASE_COLLAR_BREACH"),
        ({"h128_advisory_band": "UNKNOWN_TYPO"}, "H128_ANTI_CHASE_COLLAR_BREACH"),
        ({"exchange": "CRYPTO"}, "UNSUPPORTED_EXCHANGE"),
        ({"symbol": "!!!"}, "MALFORMED_SYMBOL_IDENTITY"),
        ({"account_equity_usd": D("0")}, "ACCOUNT_EQUITY_NON_POSITIVE"),
        ({"as_of_utc": "2026-10-05T20:55:00+00:00"}, "SEALED_HOLDOUT_WINDOW_REJECTED"),
        ({"h128_chase_excursion_bps": D("260")}, "H128_ANTI_CHASE_COLLAR_BREACH"),
    ]
    for overrides, expected_reason in cases:
        dec = evaluate_large_cap_closing_incentive_entry(_valid_nasdaq_ant_candidate(**overrides))
        assert dec.admitted is False, overrides
        assert expected_reason in dec.blocking_reasons, (overrides, dec.blocking_reasons)

    # Forming 1m bar or missing 5m bar fails closed on finality.
    cand_forming = _valid_nasdaq_ant_candidate()
    forming_slots = {**cand_forming.mtf_bar_slots, "1m": {"interval": "1m", "bar_state": "FORMING"}}
    dec_forming = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=forming_slots)
    )
    assert dec_forming.admitted is False
    assert "BAR_FINALITY_UNATTESTED_1M" in dec_forming.blocking_reasons

    only_1m_slots = {"1m": cand_forming.mtf_bar_slots["1m"]}
    dec_no_5m = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=only_1m_slots)
    )
    assert dec_no_5m.admitted is False
    assert "BAR_FINALITY_UNATTESTED_5M" in dec_no_5m.blocking_reasons

    opposing_slots = _attested_closing_slots("ANT", cand_forming.scan_id, vote=-1)
    dec_opp = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=opposing_slots)
    )
    assert dec_opp.admitted is False
    assert "BAR_DIRECTION_MISMATCH_1M" in dec_opp.blocking_reasons
    assert "BAR_DIRECTION_MISMATCH_5M" in dec_opp.blocking_reasons

    # Bar timestamp inside sealed holdout fails even when as_of_utc is outside holdout.
    holdout_bar_slots = _attested_closing_slots(
        "ANT",
        cand_forming.scan_id,
        bar_1m_close_utc="2026-10-05T20:55:00+00:00",
    )
    dec_holdout_bar = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=holdout_bar_slots)
    )
    assert dec_holdout_bar.admitted is False
    assert "SEALED_HOLDOUT_WINDOW_REJECTED" in dec_holdout_bar.blocking_reasons

    # Exchange mismatch between candidate and bar attestation fails closed.
    nyse_slots = _attested_closing_slots("ANT", cand_forming.scan_id, exchange="NYSE")
    dec_exch_mismatch = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=nyse_slots)
    )
    assert dec_exch_mismatch.admitted is False
    assert "BAR_EXCHANGE_MISMATCH_1M" in dec_exch_mismatch.blocking_reasons
    assert "BAR_EXCHANGE_MISMATCH_5M" in dec_exch_mismatch.blocking_reasons

    # Nested producer_finality.source_bar_close_utc in sealed holdout & malformed bar ts fail.
    nested_holdout_slots = {
        **cand_forming.mtf_bar_slots,
        "15m": {"producer_finality": {"source_bar_close_utc": "2026-10-05T20:55:00+00:00"}},
    }
    dec_nested_ho = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=nested_holdout_slots)
    )
    assert dec_nested_ho.admitted is False
    assert "SEALED_HOLDOUT_WINDOW_REJECTED" in dec_nested_ho.blocking_reasons

    malformed_ts_slots = {
        **cand_forming.mtf_bar_slots,
        "15m": {"bar_close_utc": "not-a-timestamp"},
    }
    dec_mal_ts = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(mtf_bar_slots=malformed_ts_slots)
    )
    assert dec_mal_ts.admitted is False
    assert "MALFORMED_BAR_TIMESTAMP" in dec_mal_ts.blocking_reasons

    # Optional take-profit / stop prices above _MAX_PRICE_USD fail closed.
    dec_tp_oob = evaluate_large_cap_closing_incentive_entry(
        _valid_nasdaq_ant_candidate(desired_take_profit_price=D("1000001.00"))
    )
    assert dec_tp_oob.admitted is False
    assert "DESIRED_TAKE_PROFIT_PRICE_OUT_OF_RANGE" in dec_tp_oob.blocking_reasons


def _tca_fill(**overrides: Any) -> Any:
    from tier0_sota.live.tca_parity import ClosingIncentiveTcaFillRecord

    ts = overrides.pop("decision_ts_utc", datetime(2026, 12, 18, 21, 5, tzinfo=UTC))
    base: dict[str, Any] = {
        "symbol": "ANT",
        "exchange": "NASDAQ",
        "designated_account": "ALPACA_PA2",
        "designated_lane_id": "L2_STRUCTURAL_TREND",
        "side": "LONG",
        "session_window": "AFTER_HOURS",
        "decision_ts_utc": ts,
        "arrival_ts_utc": ts + timedelta(seconds=1),
        "fill_ts_utc": ts + timedelta(seconds=2),
        "decision_price": D("100.00"),
        "arrival_price": D("100.00"),
        "fill_price": D("100.02"),
        "qty": 1,
        "unprotected_shares_count": 0,
        "extended_hours_protected_ratio": D("1.0"),
        "paper_only": True,
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "order_eligible": False,
    }
    base.update(overrides)
    return ClosingIncentiveTcaFillRecord(**base)


def test_closing_incentive_tca_bridge_decomposes_exec_vs_delay_and_blocks_holdout() -> None:
    from pydantic import ValidationError

    from tier0_sota.live.tca_parity import (
        CLOSING_INCENTIVE_TCA_BRIDGE_SCHEMA,
        ClosingIncentiveTcaFillRecord,
        build_closing_incentive_tca_alert_after_bridge,
    )

    # Omitting explicit custody/protection fields fails closed (no manufactured compliance).
    with pytest.raises(ValidationError):
        ClosingIncentiveTcaFillRecord.model_validate(
            {
                "symbol": "ANT",
                "side": "LONG",
                "session_window": "AFTER_HOURS",
                "decision_ts_utc": datetime(2026, 12, 18, 21, 5, tzinfo=UTC),
                "arrival_ts_utc": datetime(2026, 12, 18, 21, 5, 1, tzinfo=UTC),
                "fill_ts_utc": datetime(2026, 12, 18, 21, 5, 2, tzinfo=UTC),
                "decision_price": D("100.00"),
                "arrival_price": D("100.00"),
                "fill_price": D("100.02"),
                "qty": 1,
            }
        )

    f1 = _tca_fill(
        symbol="ANT",
        side="LONG",
        session_window="AFTER_HOURS",
        decision_ts_utc=datetime(2026, 12, 18, 21, 5, tzinfo=UTC),
        decision_price=D("100.00"),
        arrival_price=D("110.00"),  # delay = +1000 bps (decision denom)
        fill_price=D("121.00"),  # exec residual = +1100 bps, IS = +2100 bps
        qty=10,
    )
    f2 = _tca_fill(
        symbol="NVDA",
        side="SHORT",
        session_window="MOC_IMBALANCE",
        decision_ts_utc=datetime(2026, 12, 17, 20, 55, tzinfo=UTC),
        decision_price=D("200.00"),
        arrival_price=D("199.80"),  # SHORT delay = +10 bps
        fill_price=D("199.70"),  # SHORT exec residual = +5 bps, IS = +15 bps
        qty=5,
    )
    bridge = build_closing_incentive_tca_alert_after_bridge([f1, f2], min_nyse_sessions=20)
    assert bridge["schema_version"] == CLOSING_INCENTIVE_TCA_BRIDGE_SCHEMA
    assert bridge["fills_count"] == 2
    assert bridge["verified_fills_count"] == 2
    assert bridge["unverified_window_fills_count"] == 0
    assert bridge["nyse_sessions_observed"] == 2
    assert bridge["nyse_session_progress"] == "2/20"
    assert bridge["optuna_unlock_session_gate_met"] is False
    assert bridge["holdout_rows_opened"] == 0
    assert bridge["unprotected_shares_count"] == 0
    assert bridge["extended_hours_protected_ratio"] == "1.0"
    assert bridge["paper_only"] is True
    assert bridge["live_execution_enabled"] is False
    assert bridge["order_eligible"] is False
    assert bridge["semi_auto_confirmed"] is False
    assert len(bridge["payload_sha256"]) == 64

    # Exact common-denominator shortfall identity: delay + exec == IS (no compounding error).
    assert bridge["fills"][0]["delay_bps"] == "1000.000000"
    assert bridge["fills"][0]["exec_bps"] == "1100.000000"
    assert bridge["fills"][0]["exec_vs_arrival_bps"] == "1000.000000"
    assert bridge["fills"][0]["is_bps"] == "2100.000000"
    assert D(bridge["mean_delay_bps"]) + D(bridge["mean_exec_bps"]) == D(bridge["mean_is_bps"])

    # Repeating-third residual allocation keeps exact additive identity at row & mean levels.
    f_third = _tca_fill(
        decision_price=D("30.00"),
        arrival_price=D("30.01"),
        fill_price=D("30.02"),
    )
    b_third = build_closing_incentive_tca_alert_after_bridge([f_third], min_nyse_sessions=20)
    row_t = b_third["fills"][0]
    assert row_t["delay_bps"] == "3.333333"
    assert row_t["exec_bps"] == "3.333334"
    assert row_t["is_bps"] == "6.666667"
    assert D(row_t["delay_bps"]) + D(row_t["exec_bps"]) == D(row_t["is_bps"])
    assert D(b_third["mean_delay_bps"]) + D(b_third["mean_exec_bps"]) == D(b_third["mean_is_bps"])

    # Optuna unlock threshold cannot be lowered below ADR-0056 minimum (20).
    with pytest.raises(ValueError, match="min_nyse_sessions must be >= 20"):
        build_closing_incentive_tca_alert_after_bridge([f1], min_nyse_sessions=1)

    # Forged model_copy(update=...) records are re-validated fail-closed at the bridge boundary.
    tampered = f1.model_copy(
        update={
            "paper_only": False,
            "unprotected_shares_count": 10,
            "arrival_ts_utc": f1.fill_ts_utc + timedelta(hours=1),
        }
    )
    with pytest.raises(ValidationError):
        build_closing_incentive_tca_alert_after_bridge([tampered], min_nyse_sessions=20)

    # Caller Decimal rounding mode & Inexact trap do NOT affect deterministic bridge output.
    from decimal import ROUND_HALF_UP, Inexact, localcontext

    f_half = _tca_fill(
        decision_price=D("100"),
        arrival_price=D("100.000000005"),
        fill_price=D("100.000000005"),
    )
    with localcontext() as caller_ctx:
        caller_ctx.rounding = ROUND_HALF_UP
        caller_ctx.traps[Inexact] = True
        b_caller = build_closing_incentive_tca_alert_after_bridge([f_half], min_nyse_sessions=20)
        b_third_trap = build_closing_incentive_tca_alert_after_bridge(
            [f_third], min_nyse_sessions=20
        )
    assert b_caller["fills"][0]["delay_bps"] == "0.000000"
    assert b_third_trap["payload_sha256"] == b_third["payload_sha256"]

    # Malformed symbols, invalid exchanges, non-causal timestamps, and extreme prices fail closed.
    with pytest.raises(ValidationError, match="MALFORMED_SYMBOL_IDENTITY"):
        _tca_fill(symbol="!!!")
    with pytest.raises(ValidationError):
        _tca_fill(exchange="CRYPTO")
    with pytest.raises(ValidationError, match="exceeds maximum supported bound"):
        _tca_fill(decision_price=D("1"), arrival_price=D("1"), fill_price=D("1e30"))
    with pytest.raises(ValidationError, match="below minimum supported bound"):
        _tca_fill(decision_price=D("1e-60"), arrival_price=D("1e-60"), fill_price=D("1"))
    with pytest.raises(ValidationError, match="NON_CAUSAL_TCA_TIMESTAMP_ORDER"):
        _tca_fill(
            decision_ts_utc=datetime(2026, 12, 18, 21, 5, 10, tzinfo=UTC),
            arrival_ts_utc=datetime(2026, 12, 18, 21, 5, 5, tzinfo=UTC),
            fill_ts_utc=datetime(2026, 12, 18, 21, 5, 2, tzinfo=UTC),
        )

    # 20 distinct real NYSE sessions (Nov 2026, excl. weekends & Thanksgiving 2026-11-26),
    # with Black Friday 2026-11-27 at 12:45 ET (17:45 UTC) inside its 13:00 ET early close!
    nyse_nov_2026 = [
        (2, 20, 45),
        (3, 20, 45),
        (4, 20, 45),
        (5, 20, 45),
        (6, 20, 45),
        (9, 20, 45),
        (10, 20, 45),
        (11, 20, 45),
        (12, 20, 45),
        (13, 20, 45),
        (16, 20, 45),
        (17, 20, 45),
        (18, 20, 45),
        (19, 20, 45),
        (20, 20, 45),
        (23, 20, 45),
        (24, 20, 45),
        (25, 20, 45),
        (27, 17, 45),  # Early close 13:00 ET (18:00 UTC) -> 12:45 ET is real POWER_HOUR
        (30, 20, 45),
    ]
    twenty_fills = [
        _tca_fill(
            session_window="POWER_HOUR",
            decision_ts_utc=datetime(2026, 11, day, hour, minute, tzinfo=UTC),
        )
        for day, hour, minute in nyse_nov_2026
    ]
    bridge_20 = build_closing_incentive_tca_alert_after_bridge(twenty_fills, min_nyse_sessions=20)
    assert bridge_20["nyse_session_progress"] == "20/20"
    assert bridge_20["verified_fills_count"] == 20
    assert bridge_20["unverified_window_fills_count"] == 0
    assert bridge_20["optuna_unlock_session_gate_met"] is True
    assert bridge_20["holdout_rows_opened"] == 0

    # Holiday, weekend, and impossible post-early-close timestamps do NOT earn session credit
    # or pollute TCA means.
    non_session_fills = [
        _tca_fill(session_window=win, decision_ts_utc=ts, fill_price=D("105.00"))
        for win, ts in (
            ("AFTER_HOURS", datetime(2026, 11, 26, 20, 45, tzinfo=UTC)),  # Thanksgiving
            ("AFTER_HOURS", datetime(2026, 11, 28, 20, 45, tzinfo=UTC)),  # Saturday
            (
                "POWER_HOUR",
                datetime(2026, 11, 27, 20, 45, tzinfo=UTC),
            ),  # 15:45 ET after 13:00 close
        )
    ]
    bridge_ns = build_closing_incentive_tca_alert_after_bridge(
        non_session_fills, min_nyse_sessions=20
    )
    assert bridge_ns["nyse_sessions_observed"] == 0
    assert bridge_ns["verified_fills_count"] == 0
    assert bridge_ns["unverified_window_fills_count"] == 3
    assert bridge_ns["mean_is_bps"] == "0.000000"
    assert bridge_ns["nyse_session_progress"] == "0/20"
    assert bridge_ns["optuna_unlock_session_gate_met"] is False

    # Dual UTC+ET sealed holdout firewall across decision, arrival, and fill timestamps:
    # 2026-10-02 UTC AND 2026-10-16T03:30Z (2026-10-15T23:30 ET).
    for bad_ts in (
        datetime(2026, 10, 2, 0, 0, tzinfo=UTC),
        datetime(2026, 10, 16, 3, 30, tzinfo=UTC),
    ):
        with pytest.raises(ValidationError, match="SEALED_HOLDOUT_WINDOW_REJECTED"):
            _tca_fill(decision_ts_utc=bad_ts)
    with pytest.raises(ValidationError, match="SEALED_HOLDOUT_WINDOW_REJECTED"):
        _tca_fill(
            decision_ts_utc=datetime(2026, 10, 1, 23, 59, tzinfo=UTC),
            arrival_ts_utc=datetime(2026, 10, 2, 0, 0, tzinfo=UTC),
            fill_ts_utc=datetime(2026, 10, 2, 0, 1, tzinfo=UTC),
        )
    with pytest.raises(ValidationError, match="SEALED_HOLDOUT_WINDOW_REJECTED"):
        _tca_fill(
            decision_ts_utc=datetime(2026, 10, 1, 23, 58, tzinfo=UTC),
            arrival_ts_utc=datetime(2026, 10, 1, 23, 59, tzinfo=UTC),
            fill_ts_utc=datetime(2026, 10, 2, 0, 0, tzinfo=UTC),
        )
