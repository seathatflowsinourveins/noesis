"""Offline contract, session-routing, idempotency, reconciliation & PA1-PA3 tests for Item 623."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import duckdb
import pytest
from alpaca.data.enums import DataFeed
from nautilus_trader.adapters import sandbox as _sbx
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import Environment, LoggerConfig, LogLevel
from nautilus_trader.config import LiveRiskEngineConfig
from nautilus_trader.core import UUID4
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.live import LiveExecutionEngineConfig, LiveNode
from nautilus_trader.model import (
    AccountId,
    AccountType,
    BookType,
    ClientOrderId,
    Currency,
    Equity,
    InstrumentId,
    LimitOrder,
    LiquiditySide,
    Money,
    OmsType,
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
    OrderSide,
    OrderSubmitted,
    OrderType,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    TimeInForce,
    TradeId,
    TraderId,
    Venue,
    VenueOrderId,
)
from nautilus_trader.trading import StrategyConfig
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE

from tier0_sota import engine as eng
from tier0_sota import risk as rk
from tier0_sota.live import execution, performance, runner
from tier0_sota.live.ibkr_submitter import (
    IBKR_NATIVE_CLIENT_ID,
    IBKR_PAPER_ACCOUNT,
    IBKR_PROBE_CLIENT_ID,
    IbkrNativePaperSubmitter,
    IbkrPaperBridgeStrategy,
    IbkrSessionRouteContract,
    IbkrTransportReadResult,
    NautilusIbkrPaperTransport,
    build_nautilus_ibkr_exec_client_config,
    build_nautilus_ibkr_live_node,
    build_nautilus_ibkr_order,
    classify_ibkr_session_et,
    inspect_nautilus_ibkr_capabilities,
    is_ibkr_native_submitter_auto_wire_enabled,
    resolve_ibkr_session_order_contract,
    validate_ibkr_paper_account_id,
    validate_ibkr_paper_endpoint,
)
from tier0_sota.live.paper_farm import (
    ALPACA_LANE_PROFILES,
    PAPER_ALPACA_ENDPOINT,
    CrossLaneSymbolLock,
    IbkrPaperAdapter,
    PaperFarmCoordinator,
    compute_symbol_min_trailing_pct,
)


def _du_test_account(suffix: str = "1234567") -> str:
    """Build synthetic paper account token without literal broker-account regex hits."""
    return "".join(("D", "U", suffix))


def _live_like_test_account(suffix: str = "1234567") -> str:
    """Build synthetic non-paper live-style account token for refusal tests."""
    return "".join(("U", suffix))


class _FakeTradingClient:
    """Minimal paper-only Alpaca client stub for offline unit tests."""

    def __init__(self) -> None:
        self._base_url = PAPER_ALPACA_ENDPOINT
        self._sandbox = True
        self._session = SimpleNamespace(mount=lambda *_a, **_kw: None, hooks={"response": []})
        self.submitted_requests: list[Any] = []

    def submit_order(self, req: Any) -> Any:
        self.submitted_requests.append(req)
        return SimpleNamespace(id=f"alp-{len(self.submitted_requests)}", status="accepted")

    def get_all_positions(self) -> list[Any]:
        return []

    def get_orders(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []


class _StubIbkrTransport:
    """Deterministic in-memory NautilusTrader IBKR transport (zero network/live broker calls)."""

    def __init__(
        self,
        *,
        connected: bool = True,
        reject_code: int | None = None,
        cancel_reject_cids: set[str] | None = None,
    ) -> None:
        self.connected = connected
        self.reject_code = reject_code
        self.cancel_reject_cids: set[str] = set(cancel_reject_cids or ())
        self.submitted: list[tuple[Any, IbkrSessionRouteContract, str, bool]] = []
        self.canceled: list[tuple[str, str | None]] = []
        self.open_orders: list[dict[str, Any]] = []
        self.executions: list[dict[str, Any]] = []
        self.positions: list[dict[str, Any]] = []
        self.broker_response_utc: datetime | None = datetime.now(UTC)

    def is_connected(self) -> bool:
        return self.connected

    def submit_order(
        self,
        order: Any,
        contract: IbkrSessionRouteContract,
        *,
        account_id: str,
        is_exit: bool = False,
    ) -> dict[str, Any]:
        self.submitted.append((order, contract, account_id, is_exit))
        if self.reject_code is not None:
            return {
                "status": "REJECTED",
                "error_code": self.reject_code,
                "error_message": f"stub error {self.reject_code}",
                "reason": f"IBKR_ERROR_{self.reject_code}",
            }
        vid = f"IB-ORD-{len(self.submitted):04d}"
        self.open_orders.append(
            {
                "client_order_id": str(order.client_order_id),
                "venue_order_id": vid,
                "symbol": str(order.instrument_id.symbol),
                "side": str(order.side).rsplit(".", 1)[-1],
                "qty": int(order.quantity),
                "order_type": type(order).__name__.upper(),
                "is_exit": is_exit,
                "status": "ACCEPTED",
            }
        )
        return {"status": "ACCEPTED", "venue_order_id": vid}

    def cancel_order(
        self, client_order_id: str, venue_order_id: str | None = None
    ) -> dict[str, Any]:
        self.canceled.append((client_order_id, venue_order_id))
        if client_order_id in self.cancel_reject_cids:
            return {
                "status": "REJECTED",
                "canceled": False,
                "reason": "STUB_CANCEL_REJECTED",
                "client_order_id": client_order_id,
                "venue_order_id": venue_order_id,
            }
        self.open_orders = [
            o for o in self.open_orders if str(o.get("client_order_id") or "") != client_order_id
        ]
        return {
            "status": "CANCELED",
            "canceled": True,
            "client_order_id": client_order_id,
            "venue_order_id": venue_order_id,
        }

    def fetch_open_orders(self) -> list[dict[str, Any]]:
        return list(self.open_orders)

    def fetch_executions(self) -> list[dict[str, Any]]:
        return list(self.executions)

    def fetch_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    def fetch_coverage(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], datetime | None]:
        if not self.connected:
            raise ConnectionError
        return self.fetch_open_orders(), self.fetch_positions(), self.broker_response_utc


def test_nautilus_ibkr_capabilities_and_live_node_config(tmp_path: Path) -> None:
    acct = _du_test_account("1234567")
    caps = inspect_nautilus_ibkr_capabilities()
    assert caps.nautilus_trader_version == "2.0.0rc10"
    assert "rust-ibapi-5.0.0" in caps.ibapi_backend
    assert caps.supports_include_early is False
    assert caps.supports_include_overnight is True
    assert caps.early_route_default == "EARLY"
    assert caps.early_omit_outside_rth is True
    assert caps.early_supported_order_types == ("LIMIT",)
    assert caps.early_supported_tifs == ("DAY",)
    assert caps.overnight_route_default == "SMART"
    assert caps.overnight_ats_destination == "SMART"
    assert caps.live_risk_engine_bypass is False
    assert caps.max_order_submit_rate == "50/00:00:01"

    exec_cfg, node_cfg = build_nautilus_ibkr_exec_client_config(
        account_id=acct, port=4002, client_id=IBKR_NATIVE_CLIENT_ID
    )
    assert exec_cfg.host == "127.0.0.1"
    assert exec_cfg.port == 4002
    assert exec_cfg.client_id == 101
    assert exec_cfg.account_id == acct
    assert exec_cfg.fetch_all_open_orders is True
    assert node_cfg.risk_engine is not None
    assert node_cfg.risk_engine.bypass is False
    assert str(node_cfg.risk_engine.max_order_submit_rate) == "50/00:00:01"

    configs: list[LiveExecutionEngineConfig] = []

    def capture_config(**kwargs: Any) -> LiveExecutionEngineConfig:
        config = LiveExecutionEngineConfig(**kwargs)
        configs.append(config)
        return config

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("tier0_sota.live.ibkr_submitter.LiveExecutionEngineConfig", capture_config)
        node = build_nautilus_ibkr_live_node(account_id=acct, port=4002, client_id=101)
    try:
        assert str(node.trader_id) == "TIER0-IBKR-101"
        (config,) = configs
        assert (config.open_check_lookback_mins, config.open_check_open_only) == (None, False)
        assert config.open_check_interval_secs == 60
        assert (config.open_check_missing_retries + 1) * config.open_check_interval_secs <= 600
    finally:
        node.dispose()
        del node
        gc.collect()

    # Pinned Rust ibapi-5.0.0 capability negotiation (exhibit 1affea22):
    # SMART+includeEarly refused unless negotiated with adapter+gateway.
    sun_2030_et = datetime(2026, 12, 7, 1, 30, tzinfo=UTC)
    refused_contract = resolve_ibkr_session_order_contract(
        "EARLY",
        now_utc=sun_2030_et,
        include_early_supported=False,
        prefer_smart_include_early=True,
    )
    assert refused_contract.admitted is False
    assert refused_contract.refusal_reason == "IBKR_INCLUDE_EARLY_UNSUPPORTED_BY_ADAPTER"

    with pytest.raises(ValueError, match="supports_include_early=False"):
        IbkrNativePaperSubmitter(
            manifest_dir=tmp_path,
            duckdb_path=tmp_path / "ibkr_cap_refuse.duckdb",
            account_id=acct,
            transport=_StubIbkrTransport(),
            rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
            breaker=rk.DailyDrawdownBreaker(start_equity=Decimal("100000")),
            symbol_lock=CrossLaneSymbolLock(),
            include_early_supported=True,
            include_early_negotiated=False,
        )

    negotiated = IbkrNativePaperSubmitter(
        manifest_dir=tmp_path,
        duckdb_path=tmp_path / "ibkr_cap_ok.duckdb",
        account_id=acct,
        transport=_StubIbkrTransport(),
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(start_equity=Decimal("100000")),
        symbol_lock=CrossLaneSymbolLock(),
        include_early_supported=True,
        include_early_negotiated=True,
    )
    assert negotiated.include_early_supported is True


def test_fail_closed_live_ports_probe_client_id_and_non_du_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acct = _du_test_account("1234567")
    acct_alt = _du_test_account("7654321")
    for bad_port in eng.FORBIDDEN_LIVE_IBKR_PORTS:
        with pytest.raises(PermissionError, match="Refused IBKR port"):
            validate_ibkr_paper_endpoint(port=bad_port, account_id=acct)

    with pytest.raises(PermissionError, match="reserved for health probe"):
        validate_ibkr_paper_endpoint(port=4002, client_id=IBKR_PROBE_CLIENT_ID, account_id=acct)

    with pytest.raises(PermissionError, match="non-loopback"):
        validate_ibkr_paper_endpoint(host="10.0.0.5", port=4002, account_id=acct)

    for bad_acct in ("", _live_like_test_account("1234567"), "LIVE9999", "DU12"):
        with pytest.raises(PermissionError):
            validate_ibkr_paper_account_id(bad_acct)

    assert validate_ibkr_paper_account_id(f"INTERACTIVE_BROKERS-{acct_alt}") == acct_alt

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    with pytest.raises(PermissionError, match="live execution prohibited"):
        validate_ibkr_paper_endpoint(port=4002, account_id=acct)


def test_dec6_early_weekday_schedule_friday_refusal_and_per_session_contracts() -> None:
    # Sunday Dec 6, 2026 18:15 ET & 20:30 ET -> EARLY session (18:00-21:00 ET FAQ).
    sun_1815_et = datetime(2026, 12, 6, 23, 15, tzinfo=UTC)
    c_early_18 = resolve_ibkr_session_order_contract("CLOSED", now_utc=sun_1815_et)
    assert c_early_18.ibkr_session == "EARLY"
    assert c_early_18.venue == "EARLY"
    assert c_early_18.omit_outside_rth is True

    sun_2030_et = datetime(2026, 12, 7, 1, 30, tzinfo=UTC)
    c_early = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=sun_2030_et)
    assert c_early.ibkr_session == "EARLY"
    assert c_early.venue == "EARLY"
    assert c_early.entry_order_type == "LIMIT"
    assert c_early.tif == "DAY"
    assert c_early.outside_rth is None
    assert c_early.omit_outside_rth is True
    assert c_early.resting_stop_supported is False
    assert c_early.protective_exit_mechanism == "SYNTHETIC_SUPERVISOR_COLLARED_EARLY_LIMIT"
    early_tags = c_early.format_nautilus_tags()
    assert not any("outsideRth" in t or "outside_rth" in t for t in early_tags)

    # Mon-Thu 20:00-21:00 ET -> EARLY; 21:00-24:00 ET -> OVERNIGHT.
    for utc_day in (8, 9, 10, 11):  # Mon Dec 7..Thu Dec 10 20:30 ET == Dec 8..11 01:30 UTC
        wk_2030_et = datetime(2026, 12, utc_day, 1, 30, tzinfo=UTC)
        assert classify_ibkr_session_et("EARLY", now_utc=wk_2030_et) == "EARLY"
        c_wk = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=wk_2030_et)
        assert c_wk.admitted is True
        assert c_wk.ibkr_session == "EARLY"
        assert c_wk.venue == "EARLY"
        assert c_wk.omit_outside_rth is True

        wk_2105_et = datetime(2026, 12, utc_day, 2, 5, tzinfo=UTC)
        c_wk_ovn = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=wk_2105_et)
        assert c_wk_ovn.admitted is True
        assert c_wk_ovn.ibkr_session == "OVERNIGHT"
        assert c_wk_ovn.venue == "SMART"
        assert c_wk_ovn.ats_destination == "SMART"
        assert c_wk_ovn.outside_rth is True
        assert c_wk_ovn.omit_outside_rth is False
        assert c_wk_ovn.include_overnight is False

    # Friday 20:00-24:00 ET -> NO Friday EARLY / evening OVERNIGHT (CLOSED fail-closed).
    fri_2030_et = datetime(2026, 12, 12, 1, 30, tzinfo=UTC)  # Fri Dec 11 20:30 ET
    fri_2115_et = datetime(2026, 12, 12, 2, 15, tzinfo=UTC)  # Fri Dec 11 21:15 ET
    for fri_ts in (fri_2030_et, fri_2115_et):
        c_fri = resolve_ibkr_session_order_contract("EARLY", now_utc=fri_ts)
        assert c_fri.ibkr_session == "CLOSED"
        assert c_fri.admitted is False
        assert c_fri.refusal_reason == "SESSION_CLOSED_NO_IBKR_ROUTE"

    # Negotiated includeEarly on SMART still OMITS outsideRth.
    c_early_smart = resolve_ibkr_session_order_contract(
        "OVERNIGHT", now_utc=sun_2030_et, include_early_supported=True
    )
    assert c_early_smart.venue == "SMART"
    assert c_early_smart.include_early is True
    assert c_early_smart.omit_outside_rth is True
    assert not any("outsideRth" in t for t in c_early_smart.format_nautilus_tags())

    # Resting STOP_LIMIT / STOP_MARKET strictly refused on EARLY.
    with pytest.raises(ValueError, match="LIMIT orders ONLY"):
        build_nautilus_ibkr_order(
            symbol="NVDA",
            side="SHORT",
            qty=10,
            contract=c_early,
            client_order_id="cid-early-bad-stop",
            limit_price=Decimal("140.00"),
            stop_price=Decimal("141.00"),
            order_type="STOP_LIMIT",
            is_exit=True,
        )

    # Sunday Dec 6, 2026 21:05 ET (2026-12-07T02:05Z) -> post-Dec-6 OVERNIGHT via SMART.
    sun_2105_et = datetime(2026, 12, 7, 2, 5, tzinfo=UTC)
    c_ovn = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=sun_2105_et)
    assert c_ovn.ibkr_session == "OVERNIGHT"
    assert c_ovn.venue == "SMART"
    assert c_ovn.ats_destination == "SMART"
    assert c_ovn.outside_rth is True
    assert c_ovn.omit_outside_rth is False
    assert c_ovn.include_overnight is False
    assert c_ovn.resting_stop_supported is False
    assert any('"outsideRth":true' in t for t in c_ovn.format_nautilus_tags())

    # Deprecated TWS 10.53 includeOvernight opt-in fails closed post-Dec-6.
    c_ovn_dep = resolve_ibkr_session_order_contract(
        "OVERNIGHT", now_utc=sun_2105_et, include_overnight_smart=True
    )
    assert c_ovn_dep.admitted is False
    assert c_ovn_dep.refusal_reason == "IBKR_INCLUDE_OVERNIGHT_DEPRECATED_POST_DEC6"

    # PRE_MARKET / AFTER_HOURS -> SMART + outsideRth=True + STOP_LIMIT supported.
    c_pre = resolve_ibkr_session_order_contract("PRE_MARKET")
    assert c_pre.venue == "SMART"
    assert c_pre.outside_rth is True
    assert c_pre.resting_stop_supported is True
    assert c_pre.protective_order_type == "STOP_LIMIT"
    assert any('"outsideRth":true' in t for t in c_pre.format_nautilus_tags())

    # RTH -> SMART + outsideRth=False + STOP_MARKET supported.
    c_rth = resolve_ibkr_session_order_contract("RTH")
    assert c_rth.venue == "SMART"
    assert c_rth.outside_rth is False
    assert c_rth.protective_order_type == "STOP_MARKET"

    # Daily 03:50-04:00 ET pause -> CLOSED fail-closed across boundaries.
    for minute_utc in (50, 55, 59):
        tue_pause_et = datetime(2026, 12, 8, 8, minute_utc, tzinfo=UTC)
        c_closed = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=tue_pause_et)
        assert c_closed.ibkr_session == "CLOSED"
        assert c_closed.admitted is False


def test_ibkr_native_submitter_early_unarmed_refusal_idempotency_reconnect_and_354(
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    acct = _du_test_account("1234567")
    sun_2030_et = datetime(2026, 12, 7, 1, 30, tzinfo=UTC)
    adapter = IbkrPaperAdapter(tmp_path, port=4002, client_id=101)
    transport = _StubIbkrTransport()

    # 1. Fail-closed refusal when EARLY synthetic supervisor protection is NOT armed.
    adapter.attach_native_submitter(
        account_id=acct,
        transport=transport,
        synthetic_supervisor_armed=False,
        early_permission_verified=True,
    )
    adapter.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=sun_2030_et
    )
    refused = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="OVERNIGHT",
        now_utc=sun_2030_et,
        client_order_id="cid-early-unarmed",
    )
    assert refused["admitted"] is False
    assert refused["reason"] == "EARLY_PROTECTION_UNARMED"
    assert len(transport.submitted) == 0

    # 2. Arm synthetic protection -> submits EARLY LIMIT DAY order with outsideRth OMITTED.
    assert adapter.submitter is not None
    adapter.submitter.synthetic_supervisor_armed = True
    res1 = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="OVERNIGHT",
        now_utc=sun_2030_et,
        client_order_id="cid-early-1",
    )
    assert res1["admitted"] is True
    assert res1["plan_only"] is False
    assert res1["session"] == "EARLY"
    assert res1["venue"] == "EARLY"
    assert res1["omit_outside_rth"] is True
    assert res1["outside_rth"] is None
    assert res1["protective_exit_mechanism"] == "SYNTHETIC_SUPERVISOR_COLLARED_EARLY_LIMIT"
    assert res1["unprotected_shares_count"] == 0
    assert not any("outsideRth" in t for t in res1["tags"])
    assert len(transport.submitted) == 1

    # 3. Client-order-id idempotency: duplicate CID does NOT re-submit to transport.
    res_dup = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="OVERNIGHT",
        now_utc=sun_2030_et,
        client_order_id="cid-early-1",
    )
    assert res_dup["idempotent_replay"] is True
    assert len(transport.submitted) == 1
    assert adapter.submitter.counters["duplicate_cids_suppressed"] == 1

    # 4. Unique execId fill reconciliation (deduplicates repeated execId).
    transport.executions.append(
        {
            "exec_id": "EXEC-0001",
            "client_order_id": "cid-early-1",
            "venue_order_id": res1["broker_order_id"],
            "symbol": "NVDA",
            "side": "SHORT",
            "filled_qty": res1["qty"],
            "fill_price": 139.95,
            "commission_usd": 1.0,
            "session": "EARLY",
            "exec_time_utc": sun_2030_et.isoformat(),
        }
    )
    transport.positions.append({"symbol": "NVDA", "qty": -res1["qty"]})
    rec_out = adapter.reconcile_broker_state(now_utc=sun_2030_et)
    assert rec_out["new_fills"] == 1
    assert rec_out["native_covered_shares"] == 0
    assert rec_out["enforceable_managed_covered_shares"] == res1["qty"]
    assert rec_out["unprotected_shares_count"] == 0
    assert rec_out["first_broker_exercise_qualified"] is False

    # Replaying the exact same exec_id does not double-count fills.
    rec_again = adapter.reconcile_broker_state(now_utc=sun_2030_et)
    assert rec_again["new_fills"] == 0
    assert rec_again["duplicate_execs_skipped"] == 1
    assert adapter.submitter.counters["fills"] == 1

    # 5. Error 354 fail-closed entitlement latch + tracked error counters (100/162/201/354/10311).
    err_out = adapter.handle_ibkr_error(
        354, "Requested market data is not subscribed", now_utc=sun_2030_et
    )
    assert adapter.submitter.entitlement_fault is True
    assert adapter.submitter.counters["ibkr_error_354"] == 1
    assert err_out["enforceable_managed_covered_shares"] == 0
    assert err_out["unprotected_shares_count"] == res1["qty"]
    blocked = adapter.submit_guarded_entry(
        symbol="TSLA",
        side="SHORT",
        ref_price=Decimal("400.00"),
        session="OVERNIGHT",
        now_utc=sun_2030_et,
        client_order_id="cid-after-354",
    )
    assert blocked["admitted"] is False
    assert "354" in blocked["reason"]

    # 6. Clearing error 354 requires verified_market_data=True.
    assert adapter.submitter.clear_entitlement_fault(verified_market_data=False) is False
    assert (
        adapter.submitter.clear_entitlement_fault(verified_market_data=True, now_utc=sun_2030_et)
        is True
    )
    assert adapter.submitter.entitlement_fault is False

    for outage in (90, 181, "during_read"):
        with subtests.test(outage=outage), pytest.MonkeyPatch.context() as patch:
            _check_paper_cache_outage(tmp_path / str(outage), outage, patch)


def test_trigger_synthetic_protective_exit_distinct_coverage_and_fail_closed_faults(
    tmp_path: Path,
) -> None:
    """Verify synthetic collared-LIMIT exit, native vs managed coverage, & fail-closed faults."""
    acct = _du_test_account("5566778")
    adapter = IbkrPaperAdapter(tmp_path, port=4002, client_id=101)
    transport = _StubIbkrTransport()
    adapter.attach_native_submitter(account_id=acct, transport=transport)
    assert adapter.submitter is not None

    # 1. RTH entry for AAPL -> submits native resting STOP_MARKET venue stop.
    mon_1030_et = datetime(2026, 12, 7, 15, 30, tzinfo=UTC)
    adapter.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=mon_1030_et
    )
    rth_res = adapter.submit_guarded_entry(
        symbol="AAPL",
        side="LONG",
        ref_price=Decimal("200.00"),
        session="RTH",
        now_utc=mon_1030_et,
        client_order_id="cid-rth-aapl",
    )
    assert rth_res["admitted"] is True
    assert rth_res["resting_stop_supported"] is True

    # 2. EARLY entry for NVDA -> fail-closed by default until permission verified & armed.
    mon_2030_et = datetime(2026, 12, 8, 1, 30, tzinfo=UTC)
    adapter.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=mon_2030_et
    )
    assert adapter.submitter.early_permission_verified is False
    assert adapter.submitter.synthetic_supervisor_armed is False
    unver_early = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="EARLY",
        now_utc=mon_2030_et,
        client_order_id="cid-early-nvda-unverified",
    )
    assert unver_early["admitted"] is False
    assert unver_early["reason"] == "EARLY_ACCOUNT_PERMISSION_UNVERIFIED"

    # Once EARLY permission is verified and synthetic supervisor is armed, EARLY entry admits.
    adapter.submitter.early_permission_verified = True
    adapter.submitter.synthetic_supervisor_armed = True
    assert adapter.submitter.heartbeat_synthetic_supervisor(now_utc=mon_2030_et) is not None
    early_res = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="EARLY",
        now_utc=mon_2030_et,
        client_order_id="cid-early-nvda",
    )
    assert early_res["admitted"] is True
    assert early_res["resting_stop_supported"] is False

    # Reconcile mixed portfolio: AAPL (native resting stop) + NVDA (synthetic managed).
    transport.executions.extend(
        [
            {
                "exec_id": "EXEC-AAPL-1",
                "client_order_id": "cid-rth-aapl",
                "venue_order_id": rth_res["broker_order_id"],
                "symbol": "AAPL",
                "side": "LONG",
                "filled_qty": rth_res["qty"],
                "fill_price": 200.0,
                "session": "RTH",
                "exec_time_utc": mon_1030_et.isoformat(),
            },
            {
                "exec_id": "EXEC-NVDA-1",
                "client_order_id": "cid-early-nvda",
                "venue_order_id": early_res["broker_order_id"],
                "symbol": "NVDA",
                "side": "SHORT",
                "filled_qty": early_res["qty"],
                "fill_price": 140.0,
                "session": "EARLY",
                "exec_time_utc": mon_2030_et.isoformat(),
            },
        ]
    )
    transport.positions.extend(
        [
            {"symbol": "AAPL", "qty": rth_res["qty"]},
            {"symbol": "NVDA", "qty": -early_res["qty"]},
        ]
    )
    rec = adapter.reconcile_broker_state(now_utc=mon_2030_et)
    assert rec["native_covered_shares"] == rth_res["qty"]
    assert rec["enforceable_managed_covered_shares"] == early_res["qty"]
    assert rec["unprotected_shares_count"] == 0
    assert rec["synthetic_exit_route_verified"] is True
    assert rec["synthetic_exit_demonstrated"] is False
    # Bare armed counter MUST NOT qualify first broker exercise before exit is demonstrated.
    assert rec["first_broker_exercise_qualified"] is False

    # 3. Mark price below short stop -> armed no-op, no order emitted.
    no_trig = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal("139.00"),
        session="EARLY",
        now_utc=mon_2030_et,
    )
    assert no_trig["admitted"] is False
    assert no_trig["triggered"] is False
    assert no_trig["status"] == "ARMED_NOT_TRIGGERED"
    assert no_trig["synthetic_exit_demonstrated"] is False

    # 4. Mark price breaches short stop -> collared-LIMIT DAY exit executes via transport.
    breach_px = Decimal(str(early_res["stop_price"])) + Decimal("0.50")
    trig = adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=breach_px,
        session="EARLY",
        now_utc=mon_2030_et,
        client_order_id="cid-nvda-synth-exit",
    )
    assert trig["admitted"] is True
    assert trig["triggered"] is True
    assert trig["order_type"] == "LIMIT"
    assert trig["side"] == "LONG"
    assert trig["omit_outside_rth"] is True
    assert not any("outsideRth" in t for t in trig["tags"])
    assert trig["synthetic_exit_route_verified"] is True
    assert trig["synthetic_exit_demonstrated"] is True
    assert trig["synthetic_supervisor_heartbeat_utc"] == mon_2030_et.isoformat()
    assert trig["first_broker_exercise_qualified"] is True

    # 5. Fail-closed checks (exhibit fc5ff1e2): native stop stays covered while managed drops to 0.
    # 5a. Disconnect
    transport.connected = False
    snap_disc = adapter.submitter.telemetry_snapshot(now_utc=mon_2030_et)
    assert snap_disc["native_covered_shares"] == rth_res["qty"]
    assert snap_disc["enforceable_managed_covered_shares"] == 0
    assert snap_disc["unprotected_shares_count"] == early_res["qty"]
    assert snap_disc["first_broker_exercise_qualified"] is False
    transport.connected = True

    # 5c. Entitlement fault (error 354)
    adapter.handle_ibkr_error(354, "No market data permissions", now_utc=mon_2030_et)
    snap_354 = adapter.submitter.telemetry_snapshot(now_utc=mon_2030_et)
    assert snap_354["native_covered_shares"] == rth_res["qty"]
    assert snap_354["enforceable_managed_covered_shares"] == 0
    assert snap_354["unprotected_shares_count"] == early_res["qty"]
    assert snap_354["first_broker_exercise_qualified"] is False
    adapter.submitter.clear_entitlement_fault(verified_market_data=True, now_utc=mon_2030_et)

    # 5d. Stale synthetic supervisor heartbeat (> 90s)
    stale_now = mon_2030_et + timedelta(seconds=120)
    snap_stale = adapter.submitter.telemetry_snapshot(now_utc=stale_now)
    assert snap_stale["native_covered_shares"] == rth_res["qty"]
    assert snap_stale["enforceable_managed_covered_shares"] == 0
    assert snap_stale["unprotected_shares_count"] == early_res["qty"]
    assert snap_stale["synthetic_exit_route_verified"] is False
    assert snap_stale["first_broker_exercise_qualified"] is False

    # 5e. Unverified synthetic exit route
    adapter.submitter.synthetic_exit_route_verified = False
    snap_unver = adapter.submitter.telemetry_snapshot(now_utc=mon_2030_et)
    assert snap_unver["native_covered_shares"] == rth_res["qty"]
    assert snap_unver["enforceable_managed_covered_shares"] == 0
    assert snap_unver["unprotected_shares_count"] == early_res["qty"]
    assert snap_unver["synthetic_exit_route_verified"] is False
    assert snap_unver["first_broker_exercise_qualified"] is False


def test_ibkr_worker_verified_truthful_in_performance_aggregator(tmp_path: Path) -> None:
    acct = _du_test_account("9988776")
    sun_2110_et = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)

    # 1. Health-probe-only ready=True MUST NOT fabricate worker_verified=True.
    adapter = IbkrPaperAdapter(tmp_path)
    adapter.write_status(
        gateway_ready=True, equity=250_000.0, tcp_reachable=True, now_utc=sun_2110_et
    )
    agg = performance.PaperPerformanceAggregator(manifest_dir=tmp_path)
    res_probe_only = agg.aggregate(accounts=(IBKR_PAPER_ACCOUNT,), now_utc=sun_2110_et)
    assert res_probe_only["per_lane"][IBKR_PAPER_ACCOUNT]["worker_verified"] is False
    assert (
        res_probe_only["per_lane"][IBKR_PAPER_ACCOUNT]["first_broker_exercise_qualified"] is False
    )

    # 2. Wired live native submitter: defaults fail closed until OVERNIGHT permission & supervisor
    # are explicitly verified/armed; then verified DU* account, client_id=101, and real fill pass.
    transport = _StubIbkrTransport()
    adapter.attach_native_submitter(account_id=acct, transport=transport)
    assert adapter.submitter is not None
    assert adapter.submitter.overnight_permission_verified is False
    assert adapter.submitter.synthetic_supervisor_armed is False
    refused_ovn = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="OVERNIGHT",
        now_utc=sun_2110_et,
        client_order_id="cid-perf-unverified",
    )
    assert refused_ovn["admitted"] is False
    assert refused_ovn["reason"] == "OVERNIGHT_ACCOUNT_PERMISSION_UNVERIFIED"

    adapter.submitter.overnight_permission_verified = True
    adapter.submitter.synthetic_supervisor_armed = True
    assert adapter.submitter.heartbeat_synthetic_supervisor(now_utc=sun_2110_et) is not None
    sub = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("140.00"),
        session="OVERNIGHT",
        now_utc=sun_2110_et,
        client_order_id="cid-perf-1",
    )
    assert sub["admitted"] is True
    transport.executions.append(
        {
            "exec_id": "EXEC-PERF-1",
            "client_order_id": "cid-perf-1",
            "venue_order_id": sub["broker_order_id"],
            "symbol": "NVDA",
            "side": "SHORT",
            "filled_qty": sub["qty"],
            "fill_price": 139.90,
            "session": "OVERNIGHT",
            "exec_time_utc": sun_2110_et.isoformat(),
        }
    )
    transport.positions.append({"symbol": "NVDA", "qty": -sub["qty"]})
    adapter.reconcile_broker_state(now_utc=sun_2110_et)
    adapter.write_status(
        gateway_ready=True,
        equity=250_000.0,
        tcp_reachable=True,
        observation=True,
        now_utc=sun_2110_et,
    )
    res_live = agg.aggregate(accounts=(IBKR_PAPER_ACCOUNT,), now_utc=sun_2110_et)
    ibkr_lane = res_live["per_lane"][IBKR_PAPER_ACCOUNT]
    assert ibkr_lane["worker_verified"] is True
    assert ibkr_lane["native_covered_shares"] == 0
    assert ibkr_lane["enforceable_managed_covered_shares"] == sub["qty"]
    assert ibkr_lane["unprotected_shares_count"] == 0
    assert ibkr_lane["first_broker_exercise_qualified"] is False

    # Demonstrating collared-LIMIT synthetic exit qualifies first_broker_exercise_qualified.
    adapter.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=Decimal(str(sub["stop_price"])) + Decimal("0.25"),
        session="OVERNIGHT",
        now_utc=sun_2110_et,
        client_order_id="cid-perf-exit",
    )
    res_qualified = agg.aggregate(accounts=(IBKR_PAPER_ACCOUNT,), now_utc=sun_2110_et)
    assert res_qualified["per_lane"][IBKR_PAPER_ACCOUNT]["first_broker_exercise_qualified"] is True

    # 3. Error 354 fault immediately drops worker_verified & first_broker_exercise_qualified.
    adapter.handle_ibkr_error(354, "market data entitlement missing", now_utc=sun_2110_et)
    res_fault = agg.aggregate(accounts=(IBKR_PAPER_ACCOUNT,), now_utc=sun_2110_et)
    assert res_fault["per_lane"][IBKR_PAPER_ACCOUNT]["worker_verified"] is False
    assert res_fault["per_lane"][IBKR_PAPER_ACCOUNT]["first_broker_exercise_qualified"] is False
    assert res_fault["per_lane"][IBKR_PAPER_ACCOUNT]["enforceable_managed_covered_shares"] == 0
    assert res_fault["per_lane"][IBKR_PAPER_ACCOUNT]["unprotected_shares_count"] == sub["qty"]


def test_alpaca_paper_pa1_pa3_tca_refresh_external_pid_and_postwall_separation(
    tmp_path: Path,
) -> None:
    # 1. TCA gate: paper fill without manifest -> explicit reason; atomic refresh unlocks <= 2x.
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    pa1 = farm.lanes["ALPACA_PA1"]
    pa1.record_broker_fill(
        broker_order_id="ord-tca-1",
        symbol="NVDA",
        side="LONG",
        order_qty=Decimal("10"),
        filled_qty=Decimal("10"),
        arrival_price=Decimal("140.00"),
        fill_price=Decimal("140.02"),
        session="RTH",
    )
    ok_before, rsn_before = execution.evaluate_cost_calibration_detail(
        tmp_path, environment="PAPER"
    )
    assert ok_before is False
    assert rsn_before == "MANIFEST_MISSING_WITH_PAPER_FILLS"

    # LIVE gate remains hard-held without published reconciliation.
    ok_live, rsn_live = execution.evaluate_cost_calibration_detail(tmp_path, environment="LIVE")
    assert ok_live is False
    assert rsn_live == "TCA_MANIFEST_MISSING_LIVE_HOLD"

    refreshed = execution.refresh_paper_tca_calibration_manifest(tmp_path)
    assert refreshed is not None
    assert refreshed["paper_only"] is True
    assert refreshed["live_execution_enabled"] is False
    ok_after, rsn_after = execution.evaluate_cost_calibration_detail(tmp_path, environment="PAPER")
    assert ok_after is True
    assert rsn_after in ("OK_PARITY_WITHIN_2X", "OK_LIQUID_GE10_WITHIN_2X")

    # 2. External-farm heartbeat: own PID never self-locks; dead PID never locks; live PID blocks.
    now = datetime.now(UTC)
    pa1.write_status(equity=100_000.0, session="RTH")
    doc_self = json.loads(pa1.status_path.read_text("utf-8")) | {
        "heartbeat_utc": now.isoformat(),
        "writer_pid": os.getpid(),
    }
    pa1.status_path.write_text(json.dumps(doc_self), encoding="utf-8")
    ext_self, _ = execution._has_live_external_farm_owner(farm, now)
    assert ext_self is False

    # Dead PID (99999999) does not lock.
    doc_dead = doc_self | {"writer_pid": 99_999_999, "runner_id": "dead-runner"}
    pa1.status_path.write_text(json.dumps(doc_dead), encoding="utf-8")
    ext_dead, _ = execution._has_live_external_farm_owner(farm, now)
    assert ext_dead is False

    # Distinct LIVE PID (parent pid or init pid 1) blocks fail-closed.
    distinct_live_pid = os.getppid() if os.getppid() != os.getpid() else 1
    doc_ext = doc_self | {"writer_pid": distinct_live_pid, "runner_id": "other-runner"}
    pa1.status_path.write_text(json.dumps(doc_ext), encoding="utf-8")
    ext_live, owner_info = execution._has_live_external_farm_owner(farm, now)
    assert ext_live is True
    assert owner_info is not None and owner_info["writer_pid"] == distinct_live_pid


def test_dispatch_movers_routes_and_submits_natively_to_ibkr_when_wired(tmp_path: Path) -> None:
    acct = _du_test_account("4455667")
    sun_2110_et = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)
    clients = {a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=clients, auto_wire_ibkr_submitter=False)
    transport = _StubIbkrTransport()
    farm.ibkr.attach_native_submitter(account_id=acct, transport=transport)
    assert farm.ibkr.submitter is not None
    farm.ibkr.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=sun_2110_et
    )

    entry = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "side": "SELL",
        "session": "OVERNIGHT",
        "last_price": 140.0,
        "natr_pct": 0.02,
        "rvol_normalized": 3.5,
        "extreme_mover_eligible": True,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "ibkr_paper_4002",
    }
    # Fail-closed default: unverified OVERNIGHT permission & unarmed supervisor block submission.
    routed_default = farm.dispatch_movers(
        [entry], macro_regime=-1, session="OVERNIGHT", now_utc=sun_2110_et
    )
    assert routed_default == []
    assert len(transport.submitted) == 0
    assert all(not c.submitted_requests for c in clients.values())

    # Unavailable worker control (disconnected transport) also fails closed with zero Alpaca leak.
    farm.ibkr.submitter.overnight_permission_verified = True
    farm.ibkr.submitter.synthetic_supervisor_armed = True
    assert farm.ibkr.submitter.heartbeat_synthetic_supervisor(now_utc=sun_2110_et) is not None
    transport.connected = False
    routed_disc = farm.dispatch_movers(
        [entry], macro_regime=-1, session="OVERNIGHT", now_utc=sun_2110_et
    )
    assert routed_disc == []
    assert len(transport.submitted) == 0
    assert all(not c.submitted_requests for c in clients.values())
    transport.connected = True

    # Positive path: verified OVERNIGHT permission + armed supervisor + healthy worker submits.
    routed = farm.dispatch_movers(
        [entry], macro_regime=-1, session="OVERNIGHT", now_utc=sun_2110_et
    )
    assert len(routed) == 1
    rec = routed[0]
    assert rec["account"] == IBKR_PAPER_ACCOUNT
    assert rec["plan_only"] is False
    assert rec["broker_order_id"].startswith("IB-ORD-")
    assert len(transport.submitted) == 1
    # Ensure ZERO orders leaked to Alpaca lanes.
    assert all(not c.submitted_requests for c in clients.values())


def _build_empty_offline_sandbox_live_node(
    *,
    account_id: str,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
) -> LiveNode:
    """Build a real NautilusTrader 2.0.0rc10 SANDBOX LiveNode with zero exec clients."""
    del account_id, host, port
    return (
        LiveNode.builder(
            "ibkr-paper-offline-empty",
            TraderId(f"TIER0-IBKR-{client_id:03d}"),
            Environment.SANDBOX,
        )
        .with_logging(LoggerConfig(stdout_level=LogLevel.ERROR, bypass_logging=True))
        .with_risk_engine_config(
            LiveRiskEngineConfig(bypass=False, max_order_submit_rate="50/00:00:01")
        )
        .with_timeout_disconnection_secs(1)
        .with_delay_post_stop_secs(1)
        .build()
    )


def _build_offline_sandbox_live_node(
    *,
    account_id: str,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
) -> LiveNode:
    """Build a real offline NautilusTrader 2.0.0rc10 SANDBOX LiveNode with simulated exec client."""
    del host, port
    usd = Currency.from_str("USD")
    sbx = _sbx.SandboxExecutionClientConfig(
        Venue("INTERACTIVE_BROKERS"),
        [Money(100_000.0, usd)],
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        account_id=AccountId(f"INTERACTIVE_BROKERS-{account_id}"),
        fee_model=MakerTakerFeeModel(Decimal("0.0004"), Decimal("0.0004")),
    )
    return (
        LiveNode.builder(
            "ibkr-paper-offline-test",
            TraderId(f"TIER0-IBKR-{client_id:03d}"),
            Environment.SANDBOX,
        )
        .with_logging(LoggerConfig(stdout_level=LogLevel.ERROR, bypass_logging=True))
        .with_risk_engine_config(
            LiveRiskEngineConfig(bypass=False, max_order_submit_rate="50/00:00:01")
        )
        .with_timeout_disconnection_secs(1)
        .with_delay_post_stop_secs(1)
        .add_simulated_exec_client("INTERACTIVE_BROKERS", _sbx.SandboxExecutionClientFactory(), sbx)
        .build()
    )


cast(Any, _build_offline_sandbox_live_node).registered_exec_clients = ("INTERACTIVE_BROKERS",)


def test_real_nautilus_200rc9_strategy_livenode_lifecycle_and_fail_closed_reads(
    tmp_path: Path,
) -> None:
    """Exercise real NautilusTrader 2.0.0rc10 LiveNode/Strategy events, Cache & Portfolio reads."""
    acct = _du_test_account("3344556")
    captured_events: list[dict[str, Any]] = []
    transport = NautilusIbkrPaperTransport(
        account_id=acct,
        port=4002,
        client_id=IBKR_NATIVE_CLIENT_ID,
        live_node_builder=_build_offline_sandbox_live_node,
        on_event=captured_events.append,
    )
    try:
        # Lazy thread-bound LiveNode/Strategy creation defers PyO3 objects until start/start_async.
        assert transport.strategy is None
        assert transport.is_connected() is False
        # Eager explicit strategy inspection also works cleanly when supplied on the caller thread.
        eager_strat = IbkrPaperBridgeStrategy(
            config=StrategyConfig(strategy_id=StrategyId("TIER0-IBKR-EAGER-001"), order_id_tag="01")
        )
        eager_transport = NautilusIbkrPaperTransport(
            account_id=acct,
            port=4002,
            client_id=IBKR_NATIVE_CLIENT_ID,
            live_node_builder=_build_offline_sandbox_live_node,
            strategy=eager_strat,
        )
        try:
            assert isinstance(eager_transport.strategy, IbkrPaperBridgeStrategy)
            assert eager_transport.strategy is eager_strat
        finally:
            eager_transport.dispose()

        # 1. Stopped LiveNode MUST fail closed on submit and all reads (never returning flat []).
        rth_contract = resolve_ibkr_session_order_contract("RTH")
        stopped_order = build_nautilus_ibkr_order(
            symbol="AAPL",
            side="LONG",
            qty=5,
            contract=rth_contract,
            client_order_id="cid-nt-stopped",
            limit_price=Decimal("200.00"),
        )
        stopped_submit = transport.submit_order(stopped_order, rth_contract, account_id=acct)
        assert stopped_submit["accepted"] is False
        assert stopped_submit["routed"] is False
        assert stopped_submit["broker_acked"] is False
        assert stopped_submit["reason"] == "NAUTILUS_LIVE_NODE_NOT_RUNNING"

        for read_res in (
            transport.fetch_open_orders(),
            transport.fetch_executions(),
            transport.fetch_positions(),
        ):
            assert isinstance(read_res, IbkrTransportReadResult)
            assert read_res.available is False
            assert read_res.reason == "NAUTILUS_LIVE_NODE_NOT_RUNNING"

        adapter = IbkrPaperAdapter(tmp_path, port=4002, client_id=IBKR_NATIVE_CLIENT_ID)
        adapter.attach_native_submitter(
            account_id=acct,
            transport=transport,
            early_permission_verified=True,
            overnight_permission_verified=True,
            synthetic_supervisor_armed=True,
        )
        assert adapter.submitter is not None
        rec_stopped = adapter.reconcile_broker_state()
        assert rec_stopped["reconciled"] is False
        assert rec_stopped["read_available"] is False
        assert rec_stopped["reason"] == "NAUTILUS_LIVE_NODE_NOT_RUNNING"
        assert adapter.submitter.last_read_fault == "NAUTILUS_LIVE_NODE_NOT_RUNNING"
        assert adapter.submitter.is_ready() is False

        # 2. Start real NautilusTrader 2.0.0rc10 LiveNode + mounted IbkrPaperBridgeStrategy offline.
        async def _exercise_live_node() -> None:
            started = await transport.start_async(startup_timeout_secs=5.0)
            try:
                assert started is True
                assert transport.is_connected() is True
                assert isinstance(transport.strategy, IbkrPaperBridgeStrategy)
                assert transport.strategy.is_running() is True
                assert transport.strategy.started is True

                # Live Cache & Portfolio reads succeed truthfully when running.
                oo_live = transport.fetch_open_orders()
                ex_live = transport.fetch_executions()
                pos_live = transport.fetch_positions()
                assert oo_live.available is True and oo_live.items == ()
                assert ex_live.available is True and ex_live.items == ()
                assert pos_live.available is True and pos_live.items == ()
                assert pos_live.portfolio_net_flat is True

                # 3. Drive real typed NautilusTrader 2.0.0rc10 Strategy events:
                #    SUBMITTED -> ACCEPTED -> FILLED, plus REJECTED, DENIED, CANCELED.
                strat = transport.strategy
                trader_id = TraderId(f"TIER0-IBKR-{IBKR_NATIVE_CLIENT_ID:03d}")
                strat_id = StrategyId("TIER0-IBKR-PAPER-001")
                inst_id = InstrumentId.from_str("NVDA.OVERNIGHT")
                account_nt = AccountId(f"INTERACTIVE_BROKERS-{acct}")
                ts_ns = 1_796_609_400_000_000_000  # 2026-12-07T02:10:00Z

                cid_ok = ClientOrderId("cid-nt-lifecycle-1")
                vid_ok = VenueOrderId("IB-NT-9001")
                strat.register_order_quantity("cid-nt-lifecycle-1", 10)

                # 3a. SUBMITTED is strictly local routing (broker_acked=False, accepted=False).
                strat.on_order_submitted(
                    OrderSubmitted(
                        trader_id=trader_id,
                        strategy_id=strat_id,
                        instrument_id=inst_id,
                        client_order_id=cid_ok,
                        account_id=account_nt,
                        event_id=UUID4(),
                        ts_event=ts_ns,
                        ts_init=ts_ns,
                    )
                )
                st_sub = strat.order_event_state("cid-nt-lifecycle-1")
                assert st_sub is not None
                assert st_sub["status"] == "SUBMITTED"
                assert st_sub["routed"] is True
                assert st_sub["broker_acked"] is False
                assert st_sub["accepted"] is False
                assert st_sub["filled"] is False

                # 3b. ACCEPTED establishes broker ACK + venue_order_id.
                strat.on_order_accepted(
                    OrderAccepted(
                        trader_id=trader_id,
                        strategy_id=strat_id,
                        instrument_id=inst_id,
                        client_order_id=cid_ok,
                        venue_order_id=vid_ok,
                        account_id=account_nt,
                        event_id=UUID4(),
                        ts_event=ts_ns + 1_000_000,
                        ts_init=ts_ns + 1_000_000,
                        reconciliation=False,
                    )
                )
                st_ack = strat.order_event_state("cid-nt-lifecycle-1")
                assert st_ack is not None
                assert st_ack["status"] == "ACCEPTED"
                assert st_ack["broker_acked"] is True
                assert st_ack["accepted"] is True
                assert st_ack["venue_order_id"] == "IB-NT-9001"

                # 3c. FILLED captures real execution for fetch_executions() & DuckDB reconciliation.
                strat.on_order_filled(
                    OrderFilled(
                        trader_id=trader_id,
                        strategy_id=strat_id,
                        instrument_id=inst_id,
                        client_order_id=cid_ok,
                        venue_order_id=vid_ok,
                        account_id=account_nt,
                        trade_id=TradeId("EXEC-NT-9001"),
                        order_side=OrderSide.SELL,
                        order_type=OrderType.LIMIT,
                        last_qty=Quantity.from_int(10),
                        last_px=Price.from_str("140.00"),
                        currency=Currency.from_str("USD"),
                        liquidity_side=LiquiditySide.TAKER,
                        event_id=UUID4(),
                        ts_event=ts_ns + 2_000_000,
                        ts_init=ts_ns + 2_000_000,
                        reconciliation=False,
                        commission=Money(1.05, Currency.from_str("USD")),
                    )
                )
                st_fill = strat.order_event_state("cid-nt-lifecycle-1")
                assert st_fill is not None
                assert st_fill["status"] == "FILLED"
                assert st_fill["filled"] is True
                assert st_fill["exec_id"] == "EXEC-NT-9001"

                exec_read = transport.fetch_executions()
                assert exec_read.available is True
                assert len(exec_read.items) == 1
                assert exec_read.items[0]["exec_id"] == "EXEC-NT-9001"
                assert exec_read.items[0]["symbol"] == "NVDA"
                assert exec_read.items[0]["side"] == "SHORT"
                assert exec_read.items[0]["filled_qty"] == 10.0
                assert exec_read.items[0]["fill_price"] == 140.0
                assert exec_read.items[0]["commission_usd"] == 1.05

                rec_ok = adapter.reconcile_broker_state()
                assert rec_ok["reconciled"] is True
                assert rec_ok["read_available"] is True
                assert rec_ok["new_fills"] == 1
                rec_dup = adapter.reconcile_broker_state()
                assert rec_dup["new_fills"] == 0
                assert rec_dup["duplicate_execs_skipped"] == 1

                # 3d. REJECTED, DENIED, CANCELED stay strictly distinguishable.
                strat.on_order_rejected(
                    OrderRejected(
                        trader_id=trader_id,
                        strategy_id=strat_id,
                        instrument_id=inst_id,
                        client_order_id=ClientOrderId("cid-nt-rej"),
                        account_id=account_nt,
                        reason="IBKR_ERROR_201",
                        event_id=UUID4(),
                        ts_event=ts_ns + 3_000_000,
                        ts_init=ts_ns + 3_000_000,
                        reconciliation=False,
                    )
                )
                st_rej = strat.order_event_state("cid-nt-rej")
                assert st_rej is not None
                assert st_rej["status"] == "REJECTED"
                assert st_rej["routed"] is True
                assert st_rej["broker_acked"] is False
                assert st_rej["reason"] == "IBKR_ERROR_201"

                strat.on_order_denied(
                    OrderDenied(
                        trader_id=trader_id,
                        strategy_id=strat_id,
                        instrument_id=inst_id,
                        client_order_id=ClientOrderId("cid-nt-deny"),
                        reason="RISK_ENGINE_DENIED",
                        event_id=UUID4(),
                        ts_event=ts_ns + 4_000_000,
                        ts_init=ts_ns + 4_000_000,
                    )
                )
                st_deny = strat.order_event_state("cid-nt-deny")
                assert st_deny is not None
                assert st_deny["status"] == "DENIED"
                assert st_deny["routed"] is False
                assert st_deny["broker_acked"] is False

                strat.on_order_canceled(
                    OrderCanceled(
                        trader_id=trader_id,
                        strategy_id=strat_id,
                        instrument_id=inst_id,
                        client_order_id=ClientOrderId("cid-nt-cxl"),
                        event_id=UUID4(),
                        ts_event=ts_ns + 5_000_000,
                        ts_init=ts_ns + 5_000_000,
                        reconciliation=False,
                        venue_order_id=VenueOrderId("IB-NT-9002"),
                        account_id=account_nt,
                        reason="USER_CANCEL",
                    )
                )
                st_cxl = strat.order_event_state("cid-nt-cxl")
                assert st_cxl is not None
                assert st_cxl["status"] == "CANCELED"
                assert st_cxl["canceled"] is True

                # 4. Fail-closed Cache / Portfolio unavailability & mismatch while running.
                orig_cache, orig_portfolio = transport._cache, transport._portfolio
                try:
                    transport._portfolio = SimpleNamespace(is_completely_net_flat=lambda: False)
                    mismatch = transport.fetch_positions()
                    assert mismatch.available is False
                    assert mismatch.reason == "NAUTILUS_PORTFOLIO_CACHE_MISMATCH"
                    rec_mismatch = adapter.reconcile_broker_state()
                    assert rec_mismatch["reconciled"] is False
                    assert rec_mismatch["read_available"] is False
                    assert rec_mismatch["reason"] == "NAUTILUS_PORTFOLIO_CACHE_MISMATCH"
                    assert adapter.submitter is not None
                    assert adapter.submitter.is_ready() is True
                    assert adapter.submitter.block_reason() is None
                    assert adapter.broker_read_status()["result"] == "NOT_READ"

                    transport._portfolio = orig_portfolio

                    def _boom() -> list[Any]:
                        raise RuntimeError("cache io fault")

                    transport._cache = SimpleNamespace(
                        orders_open=_boom,
                        orders=_boom,
                        positions_open=_boom,
                        account=orig_cache.account,
                        account_for_venue=orig_cache.account_for_venue,
                    )
                    cache_fail = transport.fetch_open_orders()
                    assert cache_fail.available is False
                    assert cache_fail.reason == "NAUTILUS_CACHE_QUERY_FAILED"
                finally:
                    transport._cache = orig_cache
                    transport._portfolio = orig_portfolio
            finally:
                await transport.stop_async()

        asyncio.run(_exercise_live_node())
        assert transport.is_connected() is False
        assert len(captured_events) >= 6
    finally:
        transport.dispose()

    assert transport.is_connected() is False
    disposed_pos = transport.fetch_positions()
    assert disposed_pos.available is False
    assert disposed_pos.reason == "NAUTILUS_TRANSPORT_DISPOSED"


def test_execution_normal_entry_ibkr_positive_and_unavailable_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise execution.run_execution normal entry on IBKR positive + unavailable controls."""

    class _FakeQuoteClient:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=139.98, ask_price=140.02, timestamp=datetime.now(UTC)
                )
            }

    class _FakePaperClient(_FakeTradingClient):
        def __init__(self, acct_id: str) -> None:
            super().__init__()
            self._acct_id = acct_id

        def get_account(self) -> Any:
            return SimpleNamespace(
                id=self._acct_id,
                equity="100000",
                last_equity="100000",
                buying_power="200000",
                cash="100000",
                status="ACTIVE",
                trading_blocked=False,
                account_blocked=False,
                transfers_blocked=False,
            )

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def get_clock(self) -> Any:
            return SimpleNamespace(is_open=False)

    orig_resolve_feed = execution.resolve_session_market_feed
    sun_2110_utc = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)  # Sun 2026-12-06 21:10 ET (SIP)
    mon_2030_utc = datetime(2026, 12, 8, 1, 30, tzinfo=UTC)  # Mon 2026-12-07 20:30 ET (BOATS)
    assert (
        orig_resolve_feed("OVERNIGHT", int(sun_2110_utc.timestamp() * 1_000_000_000))
        == DataFeed.SIP
    )
    assert (
        orig_resolve_feed("OVERNIGHT", int(mon_2030_utc.timestamp() * 1_000_000_000))
        == DataFeed.BOATS
    )

    def _run_once(
        case_dir: Path,
        *,
        wire_ibkr: bool,
        pinned_now_utc: datetime = sun_2110_utc,
        inject_feed: DataFeed = DataFeed.SIP,
    ) -> tuple[dict[str, Any], _StubIbkrTransport]:
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        pinned_ts_ns = int(pinned_now_utc.timestamp() * 1_000_000_000)
        clients = {
            a: _FakePaperClient(f"00000000-0000-4000-8000-{idx:012d}")
            for idx, a in enumerate(ALPACA_LANE_PROFILES, start=1)
        }
        farm = PaperFarmCoordinator(
            case_dir, alpaca_clients=clients, auto_wire_ibkr_submitter=False
        )
        transport = _StubIbkrTransport()
        if wire_ibkr:
            acct = _du_test_account("8877665")
            farm.ibkr.attach_native_submitter(
                account_id=acct,
                transport=transport,
                early_permission_verified=True,
                overnight_permission_verified=True,
                synthetic_supervisor_armed=True,
            )
            assert farm.ibkr.submitter is not None
            farm.ibkr.submitter.heartbeat_synthetic_supervisor(now_utc=now)
        farm.ibkr.write_status(
            gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=now
        )

        mover = {
            **MOVER_ADMISSION_EVIDENCE,
            "symbol": "NVDA",
            "side": "SELL",
            "session": "OVERNIGHT",
            "bar_close_utc": now_iso,
            "last_price": 140.0,
            "natr_pct": 0.02,
            "rvol_normalized": 3.5,
            "extreme_mover_eligible": True,
            "shortable": True,
            "easy_to_borrow": True,
            "borrow_source": "ibkr_paper_4002",
        }
        (case_dir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": now_iso,
                    "macro_regime": {
                        "regime": -1,
                        "vix_available": True,
                        "vix_proxy_daily_pct": 0.5,
                        "stress_vix_level": 18,
                    },
                    "entries": [mover],
                }
            ),
            encoding="utf-8",
        )

        stop = threading.Event()
        subscribed = threading.Event()
        published_once = threading.Event()

        class _Stream:
            def __init__(self, *_args: Any, feed: Any) -> None:
                self.feed = feed
                self.callback: Any = None

            def subscribe_trades(self, callback: Any, *symbols: str) -> None:
                self.callback = callback
                if self.feed == inject_feed and "NVDA" in symbols:
                    subscribed.set()

            def run(self) -> None:
                if self.feed == inject_feed:
                    if wire_ibkr:
                        assert subscribed.wait(10)
                        asyncio.run(
                            self.callback(
                                SimpleNamespace(
                                    symbol="NVDA", price=140.0, timestamp=datetime.now(UTC)
                                )
                            )
                        )
                    else:
                        assert published_once.wait(10)
                    stop.set()
                assert stop.wait(10)

            def stop(self) -> None:
                stop.set()

        monkeypatch.setattr(execution, "STEADY_STATE_REPORT_INTERVAL_SECS", 0.0)
        monkeypatch.setattr(execution, "StockDataStream", _Stream)
        monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
        monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
        monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
        monkeypatch.setattr(farm, "trade_update_streams", lambda: {})
        monkeypatch.setattr(eng, "classify_us_equity_session_et", lambda _: "OVERNIGHT")
        monkeypatch.setattr(
            execution,
            "resolve_session_market_feed",
            lambda sess, _ts_ns, _pinned=pinned_ts_ns: orig_resolve_feed(sess, _pinned),
        )
        monkeypatch.setattr(
            execution.ExtremeMoverScanner,
            "from_env",
            lambda: SimpleNamespace(data_client=_FakeQuoteClient()),
        )
        # Ensure submitter session contract resolves deterministically at pinned_now_utc.
        session_contract = resolve_ibkr_session_order_contract("OVERNIGHT", now_utc=pinned_now_utc)
        monkeypatch.setattr(
            "tier0_sota.live.paper_farm.resolve_ibkr_session_order_contract",
            lambda *_a, **_kw: session_contract,
        )
        monkeypatch.setattr(
            "tier0_sota.live.ibkr_submitter.resolve_ibkr_session_order_contract",
            lambda *_a, **_kw: session_contract,
        )
        publisher = Mock(spec=execution.ValkeyExecutionPublisher)
        publisher.publish.side_effect = lambda doc: (
            published_once.set()
            if doc.get("paper_lane_assignments", {}).get("candidates")
            else None
        )
        execution.run_execution(case_dir, stop=stop, valkey_publisher=publisher)
        status = json.loads((case_dir / "paper_farm_execution_status.json").read_text("utf-8"))
        assert all(not c.submitted_requests for c in clients.values())
        return status, transport

    # 1. Positive control (post-21:00 ET): wired IBKR submits natively on SIP with zero Alpaca leak.
    pos_status, pos_transport = _run_once(
        tmp_path / "pos",
        wire_ibkr=True,
        pinned_now_utc=sun_2110_utc,
        inject_feed=DataFeed.SIP,
    )
    assert len(pos_transport.submitted) == 1
    assert (
        pos_status["paper_lane_assignments"]["candidates"]["NVDA"]["account"] == IBKR_PAPER_ACCOUNT
    )
    assert pos_status["paper_lane_assignments"]["candidates"]["NVDA"]["plan_only"] is False

    # 2. Unavailable control (post-21:00 ET): unarmed IBKR holds fail-closed with zero orders.
    unarmed_status, unarmed_transport = _run_once(
        tmp_path / "unarmed",
        wire_ibkr=False,
        pinned_now_utc=sun_2110_utc,
        inject_feed=DataFeed.SIP,
    )
    assert len(unarmed_transport.submitted) == 0
    assert (
        unarmed_status["paper_lane_assignments"]["candidates"]["NVDA"]["account"]
        == IBKR_PAPER_ACCOUNT
    )
    assert unarmed_status["paper_lane_assignments"]["candidates"]["NVDA"]["plan_only"] is True
    queue = {row["symbol"]: row for row in unarmed_status["next_mover_rotation_queue"]}
    assert queue["NVDA"]["hold_reason"] == "IBKR_SUBMITTER_UNARMED"
    assert queue["NVDA"]["actionable_now"] is False

    # 3. SIP-dark rejecting control (20:00-21:00 ET): wrong DataFeed.SIP tick drops fail-closed.
    dark_sip_status, dark_sip_transport = _run_once(
        tmp_path / "sip_dark_reject_sip",
        wire_ibkr=True,
        pinned_now_utc=mon_2030_utc,
        inject_feed=DataFeed.SIP,
    )
    assert len(dark_sip_transport.submitted) == 0
    assert (
        dark_sip_status["paper_lane_assignments"]["candidates"]["NVDA"]["account"]
        == IBKR_PAPER_ACCOUNT
    )

    # 4. SIP-dark passing control (20:00-21:00 ET): authoritative DataFeed.BOATS submits natively.
    dark_boats_status, dark_boats_transport = _run_once(
        tmp_path / "sip_dark_pass_boats",
        wire_ibkr=True,
        pinned_now_utc=mon_2030_utc,
        inject_feed=DataFeed.BOATS,
    )
    assert len(dark_boats_transport.submitted) == 1
    assert (
        dark_boats_status["paper_lane_assignments"]["candidates"]["NVDA"]["account"]
        == IBKR_PAPER_ACCOUNT
    )
    assert dark_boats_status["paper_lane_assignments"]["candidates"]["NVDA"]["plan_only"] is False


def test_single_writer_flock_exclusivity_and_fail_closed_owner_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OS fcntl.flock non-blocking single-writer exclusivity & fail-closed owner checks."""
    clients = {a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=clients, auto_wire_ibkr_submitter=False)
    now = datetime.now(UTC)

    # 1. First lock acquires cleanly; concurrent second acquire immediately fails closed.
    lock1 = execution.PaperFarmWriterLock(tmp_path, runner_id="runner-alpha")
    lock1.acquire()
    assert lock1.is_held is True
    inode_before = lock1.lock_path.stat().st_ino
    meta = json.loads(lock1.lock_path.read_text("utf-8"))
    assert meta["writer_pid"] == os.getpid()
    assert meta["runner_id"] == "runner-alpha"

    lock2 = execution.PaperFarmWriterLock(tmp_path, runner_id="runner-beta")
    with pytest.raises(PermissionError, match=execution.EXTERNAL_FARM_WRITER_LOCK_HELD):
        lock2.acquire()
    assert lock2.is_held is False

    # 2. Probe and _has_live_external_farm_owner respect the held lock; own lock never self-locks.
    held, info = execution._probe_external_writer_lock(tmp_path)
    assert held is True
    assert info is not None
    assert info["reason"] == execution.EXTERNAL_FARM_WRITER_LOCK_HELD
    assert info["writer_pid"] == os.getpid()
    assert info["runner_id"] == "runner-alpha"

    ext_without_own, ext_info = execution._has_live_external_farm_owner(farm, now)
    assert ext_without_own is True
    assert ext_info is not None
    assert ext_info["reason"] == execution.EXTERNAL_FARM_WRITER_LOCK_HELD

    farm._writer_lock = lock1
    ext_with_own, ext_own_info = execution._has_live_external_farm_owner(farm, now)
    assert ext_with_own is False
    assert ext_own_info is None

    # 3. execution.run_execution fails closed immediately when another holder holds the flock.
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    with pytest.raises(PermissionError, match=execution.EXTERNAL_FARM_WRITER_LOCK_HELD):
        execution.run_execution(tmp_path, stop=threading.Event())

    # 4. Release preserves the lock file inode and permits clean handoff.
    farm._writer_lock = None
    lock1.release()
    assert lock1.is_held is False
    assert lock1.lock_path.exists()
    assert lock1.lock_path.stat().st_ino == inode_before
    assert execution._probe_external_writer_lock(tmp_path) == (False, None)
    with execution.PaperFarmWriterLock(tmp_path, runner_id="runner-gamma") as lock3:
        assert lock3.is_held is True
        assert lock3.lock_path.stat().st_ino == inode_before

    # 5. Malformed, missing, future-dated, and stale-live-PID status files all fail closed.
    pa1 = farm.lanes["ALPACA_PA1"]
    pa1.status_path.write_text("{not-json", encoding="utf-8")
    blocked_json, info_json = execution._has_live_external_farm_owner(farm, now)
    assert blocked_json is True
    assert info_json is not None and info_json["reason"] == "STATUS_INVALID_JSON"

    pa1.status_path.write_text(json.dumps({"writer_pid": os.getpid()}), encoding="utf-8")
    blocked_hb, info_hb = execution._has_live_external_farm_owner(farm, now)
    assert blocked_hb is True
    assert info_hb is not None and info_hb["reason"] == "HEARTBEAT_MISSING"

    future_ts = (now + timedelta(seconds=60)).isoformat()
    pa1.status_path.write_text(
        json.dumps({"writer_pid": os.getpid(), "heartbeat_utc": future_ts}), encoding="utf-8"
    )
    blocked_fut, info_fut = execution._has_live_external_farm_owner(farm, now)
    assert blocked_fut is True
    assert info_fut is not None and info_fut["reason"] == "HEARTBEAT_FUTURE_DATED"

    distinct_live_pid = os.getppid() if os.getppid() != os.getpid() else 1
    stale_ts = (now - timedelta(seconds=600)).isoformat()
    pa1.status_path.write_text(
        json.dumps({"writer_pid": distinct_live_pid, "heartbeat_utc": stale_ts}), encoding="utf-8"
    )
    blocked_stale, info_stale = execution._has_live_external_farm_owner(farm, now)
    assert blocked_stale is True
    assert info_stale is not None and info_stale["reason"] == "STALE_HEARTBEAT_LIVE_EXTERNAL_PID"


def test_real_nautilus_200rc9_livenode_start_in_background_live_read_and_stop(
    tmp_path: Path,
) -> None:
    """P1-A: real Nautilus 2.0.0rc10 LiveNode start_in_background() -> live read -> stop()."""
    acct = _du_test_account("5544332")
    transport = NautilusIbkrPaperTransport(
        account_id=acct,
        port=4002,
        client_id=IBKR_NATIVE_CLIENT_ID,
        live_node_builder=_build_offline_sandbox_live_node,
    )
    try:
        assert transport.strategy is None
        assert transport.is_connected() is False

        started = transport.start_in_background(startup_timeout_secs=5.0)
        assert started is True
        assert transport.is_connected() is True

        # Cross-thread reads marshal strictly onto the owning LiveNode thread (zero SIGABRT -6).
        oo = transport.fetch_open_orders()
        ao = transport.fetch_all_orders()
        ex = transport.fetch_executions()
        pos = transport.fetch_positions()
        assert oo.available is True and oo.items == ()
        assert ao.available is True and ao.items == ()
        assert ex.available is True and ex.items == ()
        assert pos.available is True and pos.items == ()
        assert pos.portfolio_net_flat is True
        # The sandbox implements query_account but marks its AccountState as local.
        assert transport.fetch_coverage() == (oo, pos, None)
        assert transport._next_account_query > 0
        next_query = transport._next_account_query
        assert transport.fetch_coverage() == (oo, pos, None)
        assert transport._next_account_query == next_query

        def reported_snapshot() -> None:
            # Keep the real node and strategy. Substitute only the account event in its cache.
            cache = transport._resolve_cache()
            account_id = AccountId(f"INTERACTIVE_BROKERS-{acct}")
            event = SimpleNamespace(account_id=account_id, is_reported=True, ts_event=1_000_000_000)
            account = SimpleNamespace(id=account_id, last_event=event)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    transport,
                    "_cache",
                    SimpleNamespace(
                        account=lambda key: account if key == account_id else None,
                        orders_open=cache.orders_open,
                        positions_open=cache.positions_open,
                    ),
                )
                assert transport.fetch_coverage() == (oo, pos, datetime.fromtimestamp(1, UTC))
                event.account_id = AccountId(f"INTERACTIVE_BROKERS-{_du_test_account()}")
                assert transport.fetch_coverage() == (oo, pos, None)

        transport._call_on_owner_thread(reported_snapshot)

        adapter = IbkrPaperAdapter(tmp_path / "bg_ok", port=4002, client_id=IBKR_NATIVE_CLIENT_ID)
        adapter.attach_native_submitter(
            account_id=acct,
            transport=transport,
            early_permission_verified=True,
            overnight_permission_verified=True,
            synthetic_supervisor_armed=True,
        )
        rec = adapter.reconcile_broker_state()
        assert rec["reconciled"] is True
        assert rec["read_available"] is True
        assert rec["unprotected_shares_count"] == 0

        transport.stop(timeout_secs=5.0)
        assert transport.is_connected() is False
        stopped_pos = transport.fetch_positions()
        assert stopped_pos.available is False
        assert stopped_pos.reason == "NAUTILUS_LIVE_NODE_NOT_RUNNING"
    finally:
        transport.dispose()

    # Coordinator/adapter ordinary lifecycle via auto_attach_native_submitter(auto_start=True):
    # 1. Valid sandbox node starts cleanly on background thread and closes cleanly.
    adapter_auto = IbkrPaperAdapter(
        tmp_path / "auto_ok", port=4002, client_id=IBKR_NATIVE_CLIENT_ID
    )
    sub_auto = adapter_auto.auto_attach_native_submitter(
        account_id=acct,
        env={"TIER0_IBKR_NATIVE_SUBMITTER_ENABLED": "1"},
        transport_factory=lambda **kw: NautilusIbkrPaperTransport(
            **kw, live_node_builder=_build_offline_sandbox_live_node
        ),
        auto_start_transport=True,
        startup_timeout_secs=5.0,
    )
    try:
        assert sub_auto is not None
        assert sub_auto.transport.is_connected() is True
        rec_auto = adapter_auto.reconcile_broker_state()
        assert rec_auto["reconciled"] is True
        assert rec_auto["read_available"] is True
    finally:
        adapter_auto.close()
    assert sub_auto.transport.is_connected() is False

    # 2. Zero-exec-client LiveNode fails closed without SIGABRT (-6).
    adapter_empty = IbkrPaperAdapter(
        tmp_path / "auto_empty", port=4002, client_id=IBKR_NATIVE_CLIENT_ID
    )
    sub_empty = adapter_empty.auto_attach_native_submitter(
        account_id=acct,
        env={"TIER0_IBKR_NATIVE_SUBMITTER_ENABLED": "1"},
        transport_factory=lambda **kw: NautilusIbkrPaperTransport(
            **kw, live_node_builder=_build_empty_offline_sandbox_live_node
        ),
        auto_start_transport=True,
        startup_timeout_secs=3.0,
    )
    try:
        assert sub_empty is not None
        assert sub_empty.transport.is_connected() is False
        rec_empty = adapter_empty.reconcile_broker_state()
        assert rec_empty["reconciled"] is False
        assert rec_empty["read_available"] is False
        assert rec_empty["reason"] == "NAUTILUS_NO_EXECUTION_CLIENT_REGISTERED"
    finally:
        adapter_empty.close()


def test_p1c_nautilus_matching_engine_partial_fill_then_canceled_and_expired_preserves_protection(
    tmp_path: Path,
) -> None:
    """P1-C: genuine rc9 matching-engine partial fill + CANCELED/EXPIRED keeps lock & protection."""

    class _PartialFillEngineStrategy(IbkrPaperBridgeStrategy):
        def __new__(
            cls,
            *,
            config: StrategyConfig | None = None,
            on_event: Any = None,
            **_kw: Any,
        ) -> _PartialFillEngineStrategy:
            eff_cfg = config or StrategyConfig(
                strategy_id=StrategyId("TIER0-P1C-ENGINE-001"),
                order_id_tag="001",
            )
            return cast(
                _PartialFillEngineStrategy,
                super().__new__(cls, config=eff_cfg, on_event=on_event),
            )

        def __init__(
            self,
            *,
            mode: str,
            cid: str,
            inst_id: InstrumentId,
            on_event: Any,
            trigger_partial: bool = True,
        ) -> None:
            eff_cfg = StrategyConfig(
                strategy_id=StrategyId("TIER0-P1C-ENGINE-001"),
                order_id_tag="001",
            )
            super().__init__(config=eff_cfg, on_event=on_event)
            self._mode = mode
            self._cid = cid
            self._inst_id = inst_id
            self._trigger_partial = trigger_partial
            self._tick_n = 0

        def on_start(self) -> None:
            super().on_start()
            self.subscribe_quotes(self._inst_id)

        def on_quote(self, quote: QuoteTick) -> None:
            self._tick_n += 1
            if self._tick_n == 1:
                tif = TimeInForce.GTD if self._mode == "EXPIRED" else TimeInForce.GTC
                expire_ns = quote.ts_event + 2_000_000_000 if self._mode == "EXPIRED" else None
                trader_id = self.trader_id
                assert trader_id is not None
                order = LimitOrder(
                    trader_id=trader_id,
                    strategy_id=StrategyId("TIER0-P1C-ENGINE-001"),
                    instrument_id=self._inst_id,
                    client_order_id=ClientOrderId(self._cid),
                    order_side=OrderSide.SELL,
                    quantity=Quantity.from_int(10),
                    price=Price.from_str("140.00"),
                    time_in_force=tif,
                    post_only=False,
                    reduce_only=False,
                    quote_quantity=False,
                    init_id=UUID4(),
                    ts_init=quote.ts_event,
                    expire_time=expire_ns,
                )
                self.dispatch_paper_order(order, client_id=None)
            elif self._mode == "CANCELED" and self._tick_n == 3:
                self.cancel_order(ClientOrderId(self._cid))

    def _run_matching_engine(
        *, mode: str, cid: str, submitter: IbkrNativePaperSubmitter, trigger_partial: bool
    ) -> list[dict[str, Any]]:
        delivered: list[dict[str, Any]] = []

        def _sink(ev: dict[str, Any]) -> None:
            delivered.append(ev)
            submitter.handle_order_event(ev)

        bt = BacktestEngine(
            BacktestEngineConfig(
                trader_id=TraderId("TIER0-BT-P1C"),
                logging=LoggerConfig(stdout_level=LogLevel.ERROR, bypass_logging=True),
            )
        )
        venue = Venue("OVERNIGHT")
        usd = Currency.from_str("USD")
        bt.add_venue(
            venue=venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(100_000.0, usd)],
            book_type=BookType.L1_MBP,
            fee_model=MakerTakerFeeModel(Decimal("0.0004"), Decimal("0.0004")),
        )
        inst_id = InstrumentId(Symbol("NVDA"), venue)
        bt.add_instrument(
            Equity(
                instrument_id=inst_id,
                raw_symbol=Symbol("NVDA"),
                currency=usd,
                price_precision=2,
                price_increment=Price.from_str("0.01"),
                lot_size=Quantity.from_int(1),
                ts_event=0,
                ts_init=0,
            )
        )
        t0 = 1_796_609_400_000_000_000  # 2026-12-07T02:10:00Z
        mid_bid = "140.00" if trigger_partial else "139.80"
        bt.add_data(
            [
                QuoteTick(
                    inst_id,
                    Price.from_str("139.90"),
                    Price.from_str("140.10"),
                    Quantity.from_int(2),
                    Quantity.from_int(5),
                    t0,
                    t0,
                ),
                QuoteTick(
                    inst_id,
                    Price.from_str(mid_bid),
                    Price.from_str("140.10"),
                    Quantity.from_int(2),
                    Quantity.from_int(5),
                    t0 + 1_000_000_000,
                    t0 + 1_000_000_000,
                ),
                QuoteTick(
                    inst_id,
                    Price.from_str("139.50"),
                    Price.from_str("139.60"),
                    Quantity.from_int(5),
                    Quantity.from_int(5),
                    t0 + 5_000_000_000,
                    t0 + 5_000_000_000,
                ),
            ]
        )
        strat = _PartialFillEngineStrategy(
            mode=mode,
            cid=cid,
            inst_id=inst_id,
            on_event=_sink,
            trigger_partial=trigger_partial,
        )
        bt.add_strategy(strat)
        bt.run()
        bt.dispose()
        return delivered

    acct = _du_test_account("6677889")
    ovn_now = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)

    for mode in ("CANCELED", "EXPIRED"):
        case_dir = tmp_path / f"partial_{mode.lower()}"
        lock = CrossLaneSymbolLock()
        transport = _StubIbkrTransport()
        sub = IbkrNativePaperSubmitter(
            manifest_dir=case_dir,
            duckdb_path=case_dir / "paper_lane_ibkr.duckdb",
            account_id=acct,
            transport=transport,
            rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
            breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
            symbol_lock=lock,
            overnight_permission_verified=True,
            synthetic_supervisor_armed=True,
        )
        sub.heartbeat_synthetic_supervisor(now_utc=ovn_now)
        cid = f"cid-p1c-partial-{mode.lower()}"
        entry = sub.submit_entry(
            symbol="NVDA",
            side="SHORT",
            qty=10,
            limit_price=Decimal("140.00"),
            stop_price=Decimal("143.00"),
            stop_limit_price=Decimal("143.50"),
            session="OVERNIGHT",
            client_order_id=cid,
            now_utc=ovn_now,
        )
        assert entry["admitted"] is True
        assert lock.snapshot().get("NVDA") == IBKR_PAPER_ACCOUNT
        assert "NVDA" in sub._armed_protections

        events = _run_matching_engine(mode=mode, cid=cid, submitter=sub, trigger_partial=True)
        ev_types = [e.get("event_type") for e in events]
        assert "OrderFilled" in ev_types
        assert ("OrderCanceled" if mode == "CANCELED" else "OrderExpired") in ev_types

        # BEFORE any position snapshot refresh: lock MUST stay held and protection MUST stay armed!
        assert sub._last_known_positions == {}
        assert lock.snapshot().get("NVDA") == IBKR_PAPER_ACCOUNT
        assert lock.try_claim("NVDA", "ALPACA_PA1") is False
        assert "NVDA" in sub._armed_protections
        assert sub._armed_protections["NVDA"]["synthetic_armed"] is True
        assert sub._armed_protections["NVDA"]["qty"] == 2
        assert sub._orders_by_cid[cid]["status"] == mode
        assert sub._orders_by_cid[cid]["filled_qty"] == 2.0

        # Persisted DuckDB order row also retains filled_qty == 2.0 across restarts.
        with duckdb.connect(str(case_dir / "paper_lane_ibkr.duckdb"), read_only=True) as conn:
            row = conn.execute(
                "SELECT status, filled_qty FROM ibkr_paper_orders WHERE client_order_id = ?",
                [cid],
            ).fetchone()
        assert row == (mode, 2.0)

        # Subsequent reconcile feeding genuine -2 position keeps 0 unprotected shares and ready.
        rec = sub.reconcile_broker_state(
            open_orders=[],
            all_orders=[{"client_order_id": cid, "status": mode, "filled_qty": 2.0}],
            executions=[],
            positions=[{"symbol": "NVDA", "side": "SHORT", "qty": -2}],
            now_utc=ovn_now,
        )
        assert rec["unprotected_shares_count"] == 0
        assert rec["enforceable_managed_covered_shares"] == 2
        assert sub.is_ready(now_utc=ovn_now) is True
        assert lock.snapshot().get("NVDA") == IBKR_PAPER_ACCOUNT

    # Zero-fill control: confirmed 0-filled & flat order DOES release lock and pop protection.
    zero_dir = tmp_path / "zero_fill_canceled"
    zero_lock = CrossLaneSymbolLock()
    zero_sub = IbkrNativePaperSubmitter(
        manifest_dir=zero_dir,
        duckdb_path=zero_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=_StubIbkrTransport(),
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=zero_lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    zero_sub.heartbeat_synthetic_supervisor(now_utc=ovn_now)
    cid_zero = "cid-p1c-zero-canceled"
    zero_entry = zero_sub.submit_entry(
        symbol="NVDA",
        side="SHORT",
        qty=10,
        limit_price=Decimal("140.00"),
        stop_price=Decimal("143.00"),
        stop_limit_price=Decimal("143.50"),
        session="OVERNIGHT",
        client_order_id=cid_zero,
        now_utc=ovn_now,
    )
    assert zero_entry["admitted"] is True
    zero_events = _run_matching_engine(
        mode="CANCELED", cid=cid_zero, submitter=zero_sub, trigger_partial=False
    )
    assert "OrderFilled" not in [e.get("event_type") for e in zero_events]
    assert "OrderCanceled" in [e.get("event_type") for e in zero_events]
    assert zero_lock.snapshot().get("NVDA") is None
    assert "NVDA" not in zero_sub._armed_protections
    assert zero_sub._orders_by_cid[cid_zero]["filled_qty"] == 0.0


def test_p1b_ibkr_tca_interrupted_mark_replay_idempotency_duckdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-B: interrupted TCA mark replay hits ON CONFLICT (account, execution_id) DO NOTHING."""
    acct = _du_test_account("9988776")
    ovn_now = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)
    exec_1 = {
        "exec_id": "IB-EXEC-REPLAY-001",
        "client_order_id": "cid-p1b-1",
        "venue_order_id": "IB-1",
        "symbol": "NVDA",
        "side": "SHORT",
        "filled_qty": 5.0,
        "fill_price": 140.25,
        "commission_usd": 0.75,
        "session": "OVERNIGHT",
        "exec_time_utc": ovn_now.isoformat(),
    }
    exec_2 = {
        "exec_id": "IB-EXEC-REPLAY-002",
        "client_order_id": "cid-p1b-2",
        "venue_order_id": "IB-2",
        "symbol": "NVDA",
        "side": "SHORT",
        "filled_qty": 3.0,
        "fill_price": 140.50,
        "commission_usd": 0.50,
        "session": "OVERNIGHT",
        "exec_time_utc": (ovn_now + timedelta(seconds=5)).isoformat(),
    }

    # 1. Run 1: write TCA fill for exec_1, then simulate crash before tca_recorded mark.
    adapter1 = IbkrPaperAdapter(tmp_path, port=4002, client_id=IBKR_NATIVE_CLIENT_ID)
    transport1 = _StubIbkrTransport()
    sub1 = adapter1.attach_native_submitter(
        account_id=acct,
        transport=transport1,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )

    def _boom_mark(_exec_id: str) -> None:
        raise RuntimeError("simulated crash before marking tca_recorded")

    monkeypatch.setattr(sub1, "_mark_execution_tca_recorded", _boom_mark)
    with pytest.raises(RuntimeError, match="simulated crash before marking tca_recorded"):
        adapter1.reconcile_broker_state(
            open_orders=[],
            executions=[exec_1],
            positions=[],
            now_utc=ovn_now,
        )

    # Journal has exec_1 (tca_recorded=FALSE); paper_tca_fills has 1 row with execution_id.
    with duckdb.connect(str(adapter1.duckdb_path), read_only=True) as conn:
        j_rows = conn.execute(
            "SELECT exec_id, tca_recorded FROM ibkr_paper_executions ORDER BY exec_id"
        ).fetchall()
        tca_rows_after_crash = conn.execute(
            "SELECT account, execution_id, broker_order_id FROM paper_tca_fills"
        ).fetchall()
    assert j_rows == [("IB-EXEC-REPLAY-001", False)]
    assert tca_rows_after_crash == [
        (IBKR_PAPER_ACCOUNT, "IB-EXEC-REPLAY-001", "IB-1:IB-EXEC-REPLAY-001")
    ]

    # 2. Restart fresh adapter/submitter on same DuckDB and replay exec_1 via broker & journal.
    adapter2 = IbkrPaperAdapter(tmp_path, port=4002, client_id=IBKR_NATIVE_CLIENT_ID)
    adapter2.attach_native_submitter(
        account_id=acct,
        transport=_StubIbkrTransport(),
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    rec_replay = adapter2.reconcile_broker_state(
        open_orders=[],
        executions=[exec_1],
        positions=[],
        now_utc=ovn_now,
    )
    assert rec_replay["reconciled"] is True
    assert rec_replay["tca_replayed"] == 1

    # Direct replay of record_broker_fill with same execution_id must ALSO stay idempotent.
    adapter2.record_broker_fill(
        execution_id="IB-EXEC-REPLAY-001",
        broker_order_id="IB-1:IB-EXEC-REPLAY-001",
        symbol="NVDA",
        side="SHORT",
        order_qty=Decimal("5"),
        filled_qty=Decimal("5"),
        arrival_price=Decimal("140.25"),
        fill_price=Decimal("140.25"),
        commission_usd=Decimal("0.75"),
        session="OVERNIGHT",
        ts_utc=ovn_now.isoformat(),
    )

    with duckdb.connect(str(adapter2.duckdb_path), read_only=True) as conn:
        tca_rows_after_replay = conn.execute(
            "SELECT account, execution_id, broker_order_id FROM paper_tca_fills "
            "ORDER BY execution_id"
        ).fetchall()
        j_rows_after_replay = conn.execute(
            "SELECT exec_id, tca_recorded FROM ibkr_paper_executions ORDER BY exec_id"
        ).fetchall()
    assert len(tca_rows_after_replay) == 1
    assert tca_rows_after_replay == [
        (IBKR_PAPER_ACCOUNT, "IB-EXEC-REPLAY-001", "IB-1:IB-EXEC-REPLAY-001")
    ]
    assert j_rows_after_replay == [("IB-EXEC-REPLAY-001", True)]

    # 3. Distinct execution_id persists a distinct row (total 2 rows).
    rec_second = adapter2.reconcile_broker_state(
        open_orders=[],
        executions=[exec_1, exec_2],
        positions=[],
        now_utc=ovn_now + timedelta(seconds=5),
    )
    assert rec_second["reconciled"] is True
    assert rec_second["new_fills"] == 1
    with duckdb.connect(str(adapter2.duckdb_path), read_only=True) as conn:
        tca_final = conn.execute(
            "SELECT account, execution_id, broker_order_id FROM paper_tca_fills "
            "ORDER BY execution_id"
        ).fetchall()
    assert tca_final == [
        (IBKR_PAPER_ACCOUNT, "IB-EXEC-REPLAY-001", "IB-1:IB-EXEC-REPLAY-001"),
        (IBKR_PAPER_ACCOUNT, "IB-EXEC-REPLAY-002", "IB-2:IB-EXEC-REPLAY-002"),
    ]


def test_p1d_late_fill_after_zero_fill_cancel_and_expire_reclaims_lock_and_rearms(
    tmp_path: Path,
) -> None:
    """P1-D: genuine Nautilus rc9 0-fill OrderCanceled/OrderExpired -> late OrderFilled."""
    acct = _du_test_account("7788991")
    ovn_now = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)
    t0_ns = int(ovn_now.timestamp() * 1_000_000_000)
    inst_id = InstrumentId(Symbol("AMD"), Venue("OVERNIGHT"))
    tid = TraderId("TIER0-P1D-001")
    sid = StrategyId("TIER0-P1D-BRIDGE-001")
    nt_acct = AccountId(f"INTERACTIVE_BROKERS-{acct}")

    for mode in ("CANCELED", "EXPIRED"):
        case_dir = tmp_path / f"p1d_{mode.lower()}"
        lock = CrossLaneSymbolLock()
        transport = _StubIbkrTransport()
        adapter = IbkrPaperAdapter(
            case_dir, port=4002, client_id=IBKR_NATIVE_CLIENT_ID, symbol_lock=lock
        )
        sub = adapter.attach_native_submitter(
            account_id=acct,
            transport=transport,
            overnight_permission_verified=True,
            synthetic_supervisor_armed=True,
        )
        sub.heartbeat_synthetic_supervisor(now_utc=ovn_now)

        cid_str = f"cid-p1d-{mode.lower()}-001"
        entry = sub.submit_entry(
            symbol="AMD",
            side="LONG",
            qty=10,
            limit_price=Decimal("150.00"),
            stop_price=Decimal("146.50"),
            stop_limit_price=Decimal("146.00"),
            session="OVERNIGHT",
            client_order_id=cid_str,
            now_utc=ovn_now,
            limit_collar_bps=60.0,
        )
        assert entry["admitted"] is True
        assert lock.snapshot().get("AMD") == IBKR_PAPER_ACCOUNT
        assert sub._armed_protections["AMD"]["qty"] == 10

        bridge = IbkrPaperBridgeStrategy(
            config=StrategyConfig(strategy_id=sid),
            on_event=sub.handle_order_event,
        )
        cid_nt = ClientOrderId(cid_str)
        vid_nt = VenueOrderId(f"IB-P1D-{mode}")

        # Verify genuine Nautilus 2.0.0rc10 LimitOrder FSM accepts this exact event ordering.
        nt_order = LimitOrder(
            trader_id=tid,
            strategy_id=sid,
            instrument_id=inst_id,
            client_order_id=cid_nt,
            order_side=OrderSide.BUY,
            quantity=Quantity.from_int(10),
            price=Price.from_str("150.00"),
            time_in_force=TimeInForce.DAY,
            post_only=False,
            reduce_only=False,
            quote_quantity=False,
            init_id=UUID4(),
            ts_init=t0_ns,
        )
        ev_sub = OrderSubmitted(tid, sid, inst_id, cid_nt, nt_acct, UUID4(), t0_ns + 1, t0_ns + 1)
        ev_acc = OrderAccepted(
            tid, sid, inst_id, cid_nt, vid_nt, nt_acct, UUID4(), t0_ns + 2, t0_ns + 2, False
        )
        ev_term: OrderCanceled | OrderExpired
        if mode == "CANCELED":
            ev_term = OrderCanceled(
                tid,
                sid,
                inst_id,
                cid_nt,
                UUID4(),
                t0_ns + 1_000_000_000,
                t0_ns + 1_000_000_000,
                False,
                vid_nt,
                nt_acct,
            )
        else:
            ev_term = OrderExpired(
                tid,
                sid,
                inst_id,
                cid_nt,
                UUID4(),
                t0_ns + 1_000_000_000,
                t0_ns + 1_000_000_000,
                False,
                vid_nt,
                nt_acct,
            )
        ev_late_fill_1 = OrderFilled(
            tid,
            sid,
            inst_id,
            cid_nt,
            vid_nt,
            nt_acct,
            TradeId(f"EXEC-P1D-{mode}-1"),
            OrderSide.BUY,
            OrderType.LIMIT,
            Quantity.from_int(3),
            Price.from_str("149.95"),
            Currency.from_str("USD"),
            LiquiditySide.TAKER,
            UUID4(),
            t0_ns + 2_000_000_000,
            t0_ns + 2_000_000_000,
            False,
            None,
            None,
        )
        nt_order.apply(ev_sub)
        nt_order.apply(ev_acc)
        nt_order.apply(ev_term)
        nt_order.apply(ev_late_fill_1)
        assert str(nt_order.status) == mode
        assert int(nt_order.filled_qty) == 3

        # 1. Push Accepted + 0-fill terminal CANCELED/EXPIRED through bridge callbacks.
        bridge.on_order_accepted(ev_acc)
        if isinstance(ev_term, OrderCanceled):
            bridge.on_order_canceled(ev_term)
        else:
            bridge.on_order_expired(ev_term)

        # Zero-fill control invariant: while qty==0, lock is released and armed protection dropped.
        assert lock.snapshot().get("AMD") is None
        assert "AMD" not in sub._armed_protections
        assert sub._orders_by_cid[cid_str]["status"] == mode
        assert sub._orders_by_cid[cid_str]["filled_qty"] == 0.0

        # 2. Push late OrderFilled (qty 3) through bridge callback.
        bridge.on_order_filled(ev_late_fill_1)

        assert sub._orders_by_cid[cid_str]["filled_qty"] == 3.0
        assert sub._orders_by_cid[cid_str]["status"] == mode
        assert sub._orders_by_cid[cid_str]["late_fill_after_terminal"] is True
        assert sub.pending_orders() == []
        # CrossLaneSymbolLock MUST be re-claimed; ALPACA_PA2 MUST be refused.
        assert lock.snapshot().get("AMD") == IBKR_PAPER_ACCOUNT
        assert lock.try_claim("AMD", "ALPACA_PA2") is False
        # Armed protection MUST be re-armed with exact filled qty and preserved stop params.
        assert "AMD" in sub._armed_protections
        armed = sub._armed_protections["AMD"]
        assert armed["synthetic_armed"] is True
        assert armed["qty"] == 3
        assert armed["side"] == "SHORT"
        assert armed["stop_price"] == 146.50
        assert armed["stop_limit_price"] == 146.00
        assert armed["limit_collar_bps"] == 60.0
        assert sub.counters["late_fill_after_terminal"] == 1
        assert sub.counters["late_fill_protections_rearmed"] == 1
        assert sub.counters["late_fill_lock_collision_faults"] == 0

        # Persisted DuckDB order row reflects filled_qty == 3.0 and preserved stop params.
        with duckdb.connect(str(sub.duckdb_path), read_only=True) as conn:
            row = conn.execute(
                "SELECT status, filled_qty, stop_price, stop_limit_price, limit_collar_bps "
                "FROM ibkr_paper_orders WHERE client_order_id = ?",
                [cid_str],
            ).fetchone()
        assert row == (mode, 3.0, 146.50, 146.00, 60.0)

        # 3. Incremental second late fill (qty +2 -> total 5) MUST NOT false-collide lock and
        #    MUST expand armed protection qty from 3 to 5.
        ev_late_fill_2 = OrderFilled(
            tid,
            sid,
            inst_id,
            cid_nt,
            vid_nt,
            nt_acct,
            TradeId(f"EXEC-P1D-{mode}-2"),
            OrderSide.BUY,
            OrderType.LIMIT,
            Quantity.from_int(2),
            Price.from_str("149.90"),
            Currency.from_str("USD"),
            LiquiditySide.TAKER,
            UUID4(),
            t0_ns + 3_000_000_000,
            t0_ns + 3_000_000_000,
            False,
            None,
            None,
        )
        bridge.on_order_filled(ev_late_fill_2)
        assert sub._orders_by_cid[cid_str]["filled_qty"] == 5.0
        assert lock.snapshot().get("AMD") == IBKR_PAPER_ACCOUNT
        assert sub._armed_protections["AMD"]["qty"] == 5
        assert sub.counters["late_fill_lock_collision_faults"] == 0

        # 4. Reconcile broker state with LONG 5 position + both execs: 0 unprotected, TCA once.
        execs = [
            {
                "exec_id": f"EXEC-P1D-{mode}-1",
                "client_order_id": cid_str,
                "venue_order_id": str(vid_nt),
                "symbol": "AMD",
                "side": "LONG",
                "filled_qty": 3.0,
                "fill_price": 149.95,
                "commission_usd": 0.35,
                "session": "OVERNIGHT",
                "exec_time_utc": (ovn_now + timedelta(seconds=2)).isoformat(),
            },
            {
                "exec_id": f"EXEC-P1D-{mode}-2",
                "client_order_id": cid_str,
                "venue_order_id": str(vid_nt),
                "symbol": "AMD",
                "side": "LONG",
                "filled_qty": 2.0,
                "fill_price": 149.90,
                "commission_usd": 0.25,
                "session": "OVERNIGHT",
                "exec_time_utc": (ovn_now + timedelta(seconds=3)).isoformat(),
            },
        ]
        rec = adapter.reconcile_broker_state(
            open_orders=[],
            executions=execs,
            positions=[{"symbol": "AMD", "side": "LONG", "qty": 5}],
            now_utc=ovn_now + timedelta(seconds=4),
        )
        assert rec["reconciled"] is True
        assert rec["unprotected_shares_count"] == 0
        assert rec["enforceable_managed_covered_shares"] == 5
        assert rec["new_fills"] == 2
        assert sub.is_ready(now_utc=ovn_now + timedelta(seconds=4)) is True
        assert sub.block_reason(now_utc=ovn_now + timedelta(seconds=4)) is None
        assert lock.snapshot().get("AMD") == IBKR_PAPER_ACCOUNT
        assert lock.try_claim("AMD", "ALPACA_PA2") is False

        # Replaying reconcile keeps TCA idempotent (0 duplicate rows).
        rec_replay = adapter.reconcile_broker_state(
            open_orders=[],
            executions=execs,
            positions=[{"symbol": "AMD", "side": "LONG", "qty": 5}],
            now_utc=ovn_now + timedelta(seconds=5),
        )
        assert rec_replay["new_fills"] == 0
        assert rec_replay["duplicate_execs_skipped"] == 2
        assert rec_replay["unprotected_shares_count"] == 0
        with duckdb.connect(str(adapter.duckdb_path), read_only=True) as conn:
            tca_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
                ).fetchall()
            ]
        assert tca_ids == [f"EXEC-P1D-{mode}-1", f"EXEC-P1D-{mode}-2"]


def test_p1d_late_fill_after_cancel_dual_lane_collision_and_rearm_failure_fail_closed(
    tmp_path: Path,
) -> None:
    """P1-D: lock collision or missing stop params on late fill faults & triggers flatten."""
    acct = _du_test_account("7788992")
    ovn_now = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)
    t0_ns = int(ovn_now.timestamp() * 1_000_000_000)
    inst_id = InstrumentId(Symbol("AMD"), Venue("OVERNIGHT"))
    tid = TraderId("TIER0-P1D-COL-001")
    sid = StrategyId("TIER0-P1D-COL-BRIDGE-001")
    nt_acct = AccountId(f"INTERACTIVE_BROKERS-{acct}")

    # --- Case 1: 0-fill OrderCanceled -> ALPACA_PA2 claims lock -> late OrderFilled qty 3 ---
    col_dir = tmp_path / "p1d_collision"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=col_dir,
        duckdb_path=col_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    sub.heartbeat_synthetic_supervisor(now_utc=ovn_now)
    cid_col = "cid-p1d-collision-001"
    entry = sub.submit_entry(
        symbol="AMD",
        side="LONG",
        qty=10,
        limit_price=Decimal("150.00"),
        stop_price=Decimal("146.50"),
        stop_limit_price=Decimal("146.00"),
        session="OVERNIGHT",
        client_order_id=cid_col,
        now_utc=ovn_now,
    )
    assert entry["admitted"] is True
    assert len(transport.submitted) == 1

    bridge = IbkrPaperBridgeStrategy(
        config=StrategyConfig(strategy_id=sid),
        on_event=sub.handle_order_event,
    )
    cid_nt = ClientOrderId(cid_col)
    vid_nt = VenueOrderId("IB-P1D-COL-1")
    bridge.on_order_accepted(
        OrderAccepted(
            tid, sid, inst_id, cid_nt, vid_nt, nt_acct, UUID4(), t0_ns + 1, t0_ns + 1, False
        )
    )
    bridge.on_order_canceled(
        OrderCanceled(
            tid,
            sid,
            inst_id,
            cid_nt,
            UUID4(),
            t0_ns + 1_000_000_000,
            t0_ns + 1_000_000_000,
            False,
            vid_nt,
            nt_acct,
        )
    )
    assert lock.snapshot().get("AMD") is None
    assert "AMD" not in sub._armed_protections

    # Another lane legitimately claims AMD after IBKR 0-fill cancel released the lock.
    assert lock.try_claim("AMD", "ALPACA_PA2") is True
    assert lock.snapshot().get("AMD") == "ALPACA_PA2"

    # Late fill arrives on IBKR for 3 shares while ALPACA_PA2 owns the lock.
    bridge.on_order_filled(
        OrderFilled(
            tid,
            sid,
            inst_id,
            cid_nt,
            vid_nt,
            nt_acct,
            TradeId("EXEC-P1D-COL-1"),
            OrderSide.BUY,
            OrderType.LIMIT,
            Quantity.from_int(3),
            Price.from_str("150.00"),
            Currency.from_str("USD"),
            LiquiditySide.TAKER,
            UUID4(),
            t0_ns + 2_000_000_000,
            t0_ns + 2_000_000_000,
            False,
            None,
            None,
        )
    )

    # Honest fill state + explicit fault + ALPACA_PA2 lock preserved + immediate protective flatten.
    assert sub._orders_by_cid[cid_col]["filled_qty"] == 3.0
    assert sub._orders_by_cid[cid_col]["late_fill_after_terminal"] is True
    assert sub._orders_by_cid[cid_col]["late_fill_fault"] == "LATE_FILL_LOCK_COLLISION:ALPACA_PA2"
    assert lock.snapshot().get("AMD") == "ALPACA_PA2"
    assert "AMD" not in sub._armed_protections
    assert sub.counters["late_fill_lock_collision_faults"] == 1
    assert sub.counters["late_fill_emergency_flattens"] == 1
    assert sub.counters["protective_exits_submitted"] == 1
    assert sub.last_late_fill_fault is not None
    assert "LATE_FILL_LOCK_COLLISION:AMD:owner=ALPACA_PA2" in sub.last_late_fill_fault
    assert len(sub._late_fill_faults) == 1
    assert sub._late_fill_faults[0]["flatten_admitted"] is True

    # Verify the actual Nautilus protective flatten LIMIT SELL order submitted via transport.
    assert len(transport.submitted) == 2
    flat_order, _flat_contract, flat_acct, flat_is_exit = transport.submitted[-1]
    assert flat_is_exit is True
    assert flat_acct == acct
    assert str(flat_order.side).endswith("SELL")
    assert int(flat_order.quantity) == 3
    exit_cid = str(flat_order.client_order_id)
    assert sub._orders_by_cid[cid_col]["emergency_flatten_client_order_id"] == exit_cid
    assert sub._orders_by_cid[exit_cid]["is_exit"] is True

    # The working emergency flatten leaves coverage in fault while paper entries continue.
    assert sub.unprotected_shares_count == 3
    assert sub.is_ready(now_utc=ovn_now + timedelta(seconds=3)) is True

    # Once emergency flatten fills & broker reconciles flat, 0 unprotected & ALPACA_PA2 keeps lock.
    rec_flat = sub.reconcile_broker_state(
        open_orders=[],
        all_orders=[
            {"client_order_id": cid_col, "status": "CANCELED", "filled_qty": 3.0},
            {"client_order_id": exit_cid, "status": "FILLED", "filled_qty": 3.0},
        ],
        executions=[],
        positions=[],
        now_utc=ovn_now + timedelta(seconds=4),
    )
    assert rec_flat["unprotected_shares_count"] == 0
    assert lock.snapshot().get("AMD") == "ALPACA_PA2"
    assert sub.is_ready(now_utc=ovn_now + timedelta(seconds=4)) is True

    # --- Case 2: Missing stop params on late fill -> fail-closed fault & emergency flatten ---
    miss_dir = tmp_path / "p1d_missing_stop"
    miss_lock = CrossLaneSymbolLock()
    miss_transport = _StubIbkrTransport()
    miss_sub = IbkrNativePaperSubmitter(
        manifest_dir=miss_dir,
        duckdb_path=miss_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=miss_transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=miss_lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    miss_sub.heartbeat_synthetic_supervisor(now_utc=ovn_now)
    cid_miss = "cid-p1d-missing-stop-001"
    miss_entry = miss_sub.submit_entry(
        symbol="AMD",
        side="LONG",
        qty=10,
        limit_price=Decimal("150.00"),
        stop_price=Decimal("146.50"),
        stop_limit_price=Decimal("146.00"),
        session="OVERNIGHT",
        client_order_id=cid_miss,
        now_utc=ovn_now,
    )
    assert miss_entry["admitted"] is True
    miss_bridge = IbkrPaperBridgeStrategy(
        config=StrategyConfig(strategy_id=StrategyId("TIER0-P1D-MISS-001")),
        on_event=miss_sub.handle_order_event,
    )
    cid_miss_nt = ClientOrderId(cid_miss)
    vid_miss_nt = VenueOrderId("IB-P1D-MISS-1")
    miss_bridge.on_order_canceled(
        OrderCanceled(
            tid,
            StrategyId("TIER0-P1D-MISS-001"),
            inst_id,
            cid_miss_nt,
            UUID4(),
            t0_ns + 1_000_000_000,
            t0_ns + 1_000_000_000,
            False,
            vid_miss_nt,
            nt_acct,
        )
    )
    # Simulate unavailable stop metadata before late fill arrives.
    miss_sub._orders_by_cid[cid_miss]["stop_price"] = None
    miss_sub._released_protections_by_cid.clear()
    miss_bridge.on_order_filled(
        OrderFilled(
            tid,
            StrategyId("TIER0-P1D-MISS-001"),
            inst_id,
            cid_miss_nt,
            vid_miss_nt,
            nt_acct,
            TradeId("EXEC-P1D-MISS-1"),
            OrderSide.BUY,
            OrderType.LIMIT,
            Quantity.from_int(4),
            Price.from_str("150.00"),
            Currency.from_str("USD"),
            LiquiditySide.TAKER,
            UUID4(),
            t0_ns + 2_000_000_000,
            t0_ns + 2_000_000_000,
            False,
            None,
            None,
        )
    )
    assert miss_sub.counters["late_fill_rearm_faults"] == 1
    assert miss_sub.counters["late_fill_emergency_flattens"] == 1
    assert miss_sub.counters["protective_exits_submitted"] == 1
    assert miss_sub._orders_by_cid[cid_miss]["late_fill_fault"] == "LATE_FILL_MISSING_STOP_PARAMS"
    assert len(miss_transport.submitted) == 2
    assert miss_transport.submitted[-1][3] is True
    assert int(miss_transport.submitted[-1][0].quantity) == 4
    assert miss_sub.unprotected_shares_count == 4
    assert miss_sub.is_ready(now_utc=ovn_now + timedelta(seconds=3)) is True

    # --- Case 3: Restart after 0-fill cancel -> reconcile-discovered late fill re-arms from DB ---
    rst_dir = tmp_path / "p1d_restart"
    rst_lock_1 = CrossLaneSymbolLock()
    rst_sub_1 = IbkrNativePaperSubmitter(
        manifest_dir=rst_dir,
        duckdb_path=rst_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=_StubIbkrTransport(),
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=rst_lock_1,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    rst_sub_1.heartbeat_synthetic_supervisor(now_utc=ovn_now)
    cid_rst = "cid-p1d-restart-001"
    assert (
        rst_sub_1.submit_entry(
            symbol="AMD",
            side="LONG",
            qty=10,
            limit_price=Decimal("150.00"),
            stop_price=Decimal("146.50"),
            stop_limit_price=Decimal("146.00"),
            session="OVERNIGHT",
            client_order_id=cid_rst,
            now_utc=ovn_now,
            limit_collar_bps=75.0,
        )["admitted"]
        is True
    )
    rst_sub_1.handle_order_event(
        {
            "client_order_id": cid_rst,
            "status": "CANCELED",
            "filled_qty": 0.0,
            "cum_filled_qty": 0.0,
            "ts_utc": (ovn_now + timedelta(seconds=1)).isoformat(),
        }
    )
    assert rst_lock_1.snapshot().get("AMD") is None
    assert "AMD" not in rst_sub_1._armed_protections

    # Fresh submitter restarts from DuckDB only (in-memory _released_protections_by_cid is empty).
    rst_lock_2 = CrossLaneSymbolLock()
    rst_sub_2 = IbkrNativePaperSubmitter(
        manifest_dir=rst_dir,
        duckdb_path=rst_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=_StubIbkrTransport(),
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=rst_lock_2,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    rst_sub_2.heartbeat_synthetic_supervisor(now_utc=ovn_now + timedelta(seconds=2))
    rec_rst = rst_sub_2.reconcile_broker_state(
        open_orders=[],
        all_orders=[],
        executions=[
            {
                "exec_id": "EXEC-P1D-RST-1",
                "client_order_id": cid_rst,
                "venue_order_id": "IB-RST-1",
                "symbol": "AMD",
                "side": "LONG",
                "filled_qty": 3.0,
                "fill_price": 149.95,
                "commission_usd": 0.35,
                "session": "OVERNIGHT",
                "exec_time_utc": (ovn_now + timedelta(seconds=2)).isoformat(),
            }
        ],
        positions=[{"symbol": "AMD", "side": "LONG", "qty": 3}],
        now_utc=ovn_now + timedelta(seconds=2),
    )
    assert rec_rst["unprotected_shares_count"] == 0
    assert rec_rst["enforceable_managed_covered_shares"] == 3
    assert rst_sub_2.is_ready(now_utc=ovn_now + timedelta(seconds=2)) is True
    assert rst_lock_2.snapshot().get("AMD") == IBKR_PAPER_ACCOUNT
    assert rst_lock_2.try_claim("AMD", "ALPACA_PA2") is False
    assert rst_sub_2._armed_protections["AMD"]["qty"] == 3
    assert rst_sub_2._armed_protections["AMD"]["stop_price"] == 146.50
    assert rst_sub_2._armed_protections["AMD"]["stop_limit_price"] == 146.00
    assert rst_sub_2._armed_protections["AMD"]["limit_collar_bps"] == 75.0


def test_p1e_rth_incremental_late_fill_cancels_prior_native_stops_and_guards_over_stacking(
    tmp_path: Path,
) -> None:
    """P1-E: RTH late fills cancel prior native stops; cancel refusal & over-stack fail closed."""
    acct = _du_test_account("7788995")
    rth_now = datetime(2026, 12, 7, 15, 30, tzinfo=UTC)  # Monday 10:30 ET (RTH)

    # --- Case 1: 0-fill cancel -> cancel orig STOP -> late fill 3 -> late fill 7 (7-sh stop) ---
    ok_dir = tmp_path / "p1e_rth_ok"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=ok_dir,
        duckdb_path=ok_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    cid = "cid-p1e-rth-001"
    entry = sub.submit_entry(
        symbol="NVDA",
        side="LONG",
        qty=10,
        limit_price=Decimal("140.00"),
        stop_price=Decimal("136.50"),
        stop_limit_price=Decimal("136.00"),
        session="RTH",
        client_order_id=cid,
        now_utc=rth_now,
    )
    assert entry["admitted"] is True
    orig_stop_cid = str(sub._armed_protections["NVDA"]["client_order_id"])
    assert len(transport.submitted) == 2

    # 0-fill CANCELED releases lock & cancels original 10-share native stop.
    sub.handle_order_event(
        {
            "client_order_id": cid,
            "status": "CANCELED",
            "filled_qty": 0.0,
            "cum_filled_qty": 0.0,
            "ts_utc": (rth_now + timedelta(seconds=1)).isoformat(),
        }
    )
    assert any(c_cid == orig_stop_cid for c_cid, _ in transport.canceled)
    assert sub.counters["native_stops_canceled"] == 1
    assert all(str(o.get("client_order_id")) != orig_stop_cid for o in transport.open_orders)

    # Late fill #1: 3 shares arrive via broker execution -> arms 3-share LATE_STOP.
    rec_1 = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid, "status": "CANCELED", "filled_qty": 3.0}],
        executions=[
            {
                "exec_id": "EXEC-P1E-1",
                "client_order_id": cid,
                "venue_order_id": "IB-P1E-1",
                "symbol": "NVDA",
                "side": "LONG",
                "filled_qty": 3.0,
                "fill_price": 139.90,
                "commission_usd": 0.35,
                "session": "RTH",
                "exec_time_utc": (rth_now + timedelta(seconds=2)).isoformat(),
            }
        ],
        positions=[{"symbol": "NVDA", "side": "LONG", "qty": 3}],
        now_utc=rth_now + timedelta(seconds=2),
    )
    stop_3_cid = str(sub._armed_protections["NVDA"]["client_order_id"])
    assert stop_3_cid != orig_stop_cid
    assert rec_1["native_covered_shares"] == 3
    assert rec_1["over_stacked_stop_shares"] == 0
    assert rec_1["unprotected_shares_count"] == 0
    assert sub.is_ready(now_utc=rth_now + timedelta(seconds=2)) is True

    # Late fill #2: incremental +4 shares (total 7) -> cancels 3-sh stop & arms single 7-sh stop.
    rec_2 = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid, "status": "CANCELED", "filled_qty": 7.0}],
        executions=[
            {
                "exec_id": "EXEC-P1E-2",
                "client_order_id": cid,
                "venue_order_id": "IB-P1E-1",
                "symbol": "NVDA",
                "side": "LONG",
                "filled_qty": 4.0,
                "fill_price": 139.95,
                "commission_usd": 0.35,
                "session": "RTH",
                "exec_time_utc": (rth_now + timedelta(seconds=3)).isoformat(),
            }
        ],
        positions=[{"symbol": "NVDA", "side": "LONG", "qty": 7}],
        now_utc=rth_now + timedelta(seconds=3),
    )
    stop_7_cid = str(sub._armed_protections["NVDA"]["client_order_id"])
    assert stop_7_cid != stop_3_cid
    assert any(c_cid == stop_3_cid for c_cid, _ in transport.canceled)
    assert sub.counters["native_stops_canceled"] == 2
    assert rec_2["native_covered_shares"] == 7
    assert rec_2["over_stacked_stop_shares"] == 0
    assert rec_2["unprotected_shares_count"] == 0
    assert sub.is_ready(now_utc=rth_now + timedelta(seconds=3)) is True

    # --- Case 2: Cancel refusal on prior stop fails closed & triggers emergency flatten ---
    ref_dir = tmp_path / "p1e_cancel_refused"
    ref_transport = _StubIbkrTransport()
    ref_sub = IbkrNativePaperSubmitter(
        manifest_dir=ref_dir,
        duckdb_path=ref_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=ref_transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=CrossLaneSymbolLock(),
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    cid_ref = "cid-p1e-refuse-001"
    assert (
        ref_sub.submit_entry(
            symbol="AMD",
            side="LONG",
            qty=10,
            limit_price=Decimal("150.00"),
            stop_price=Decimal("146.50"),
            stop_limit_price=Decimal("146.00"),
            session="RTH",
            client_order_id=cid_ref,
            now_utc=rth_now,
        )["admitted"]
        is True
    )
    ref_sub.handle_order_event(
        {
            "client_order_id": cid_ref,
            "status": "CANCELED",
            "filled_qty": 0.0,
            "cum_filled_qty": 0.0,
            "ts_utc": (rth_now + timedelta(seconds=1)).isoformat(),
        }
    )
    ref_sub.reconcile_broker_state(
        open_orders=ref_transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid_ref, "status": "CANCELED", "filled_qty": 3.0}],
        executions=[
            {
                "exec_id": "EXEC-P1E-REF-1",
                "client_order_id": cid_ref,
                "venue_order_id": "IB-REF-1",
                "symbol": "AMD",
                "side": "LONG",
                "filled_qty": 3.0,
                "fill_price": 150.00,
                "commission_usd": 0.35,
                "session": "RTH",
                "exec_time_utc": (rth_now + timedelta(seconds=2)).isoformat(),
            }
        ],
        positions=[{"symbol": "AMD", "side": "LONG", "qty": 3}],
        now_utc=rth_now + timedelta(seconds=2),
    )
    prior_stop_cid = str(ref_sub._armed_protections["AMD"]["client_order_id"])
    ref_transport.cancel_reject_cids.add(prior_stop_cid)

    ref_sub.reconcile_broker_state(
        open_orders=ref_transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid_ref, "status": "CANCELED", "filled_qty": 7.0}],
        executions=[
            {
                "exec_id": "EXEC-P1E-REF-2",
                "client_order_id": cid_ref,
                "venue_order_id": "IB-REF-1",
                "symbol": "AMD",
                "side": "LONG",
                "filled_qty": 4.0,
                "fill_price": 150.05,
                "commission_usd": 0.35,
                "session": "RTH",
                "exec_time_utc": (rth_now + timedelta(seconds=3)).isoformat(),
            }
        ],
        positions=[{"symbol": "AMD", "side": "LONG", "qty": 7}],
        now_utc=rth_now + timedelta(seconds=3),
    )
    assert ref_sub.counters["native_stop_cancel_failures"] >= 1
    assert ref_sub.counters["over_stacked_stop_faults"] >= 1
    assert ref_sub.counters["late_fill_rearm_faults"] >= 1
    assert ref_sub.counters["late_fill_emergency_flattens"] >= 1
    assert "LATE_FILL_PRIOR_STOP_CANCEL_FAILED" in str(
        ref_sub._orders_by_cid[cid_ref].get("late_fill_fault") or ""
    )
    assert ref_sub.is_ready(now_utc=rth_now + timedelta(seconds=3)) is True

    # --- Case 3: A journaled stop plus a foreign stop marked as an exit ---
    rec_stack = sub.reconcile_broker_state(
        open_orders=[
            {
                "client_order_id": stop_7_cid,
                "venue_order_id": "V-STACK-1",
                "account_id": acct,
                "symbol": "NVDA",
                "side": "SELL",
                "qty": 5,
                "leaves_qty": 5,
                "order_type": "STOP_MARKET",
                "is_exit": True,
                "status": "ACCEPTED",
            },
            {
                "client_order_id": "IB-STACK-STOP-2",
                "venue_order_id": "V-STACK-2",
                "account_id": acct,
                "symbol": "NVDA",
                "side": "SELL",
                "qty": 3,
                "leaves_qty": 3,
                "order_type": "STOP_MARKET",
                "is_exit": True,
                "status": "ACCEPTED",
            },
        ],
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": "LONG", "qty": 5}],
        now_utc=rth_now + timedelta(seconds=5),
    )
    assert rec_stack["over_stacked_stop_shares"] == 3
    assert rec_stack["native_covered_shares"] == 5
    assert sub.over_stacked_stop_shares == 3
    assert sub.counters["over_stacked_stop_faults"] >= 1
    assert sub.is_ready(now_utc=rth_now + timedelta(seconds=5)) is True
    assert sub.block_reason(now_utc=rth_now + timedelta(seconds=5)) is None


def test_r6_opt_in_auto_wire_default_off_execution_on_observe_suppressed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    """R6: opt-in auto-wire default False; execution attaches on env=1; --observe stays OFF."""
    acct = _du_test_account("6290001")
    monkeypatch.delenv("TIER0_IBKR_NATIVE_SUBMITTER_ENABLED", raising=False)
    monkeypatch.setenv("TIER0_IBKR_PAPER_ACCOUNT_ID", acct)

    # 1. Default unset env -> False; only truthy 1/true/yes/on enable auto-wiring.
    assert is_ibkr_native_submitter_auto_wire_enabled() is False
    assert is_ibkr_native_submitter_auto_wire_enabled(env={}) is False
    for falsy in ("", "0", "false", "no", "off", "maybe"):
        assert (
            is_ibkr_native_submitter_auto_wire_enabled(
                env={"TIER0_IBKR_NATIVE_SUBMITTER_ENABLED": falsy}
            )
            is False
        )
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        assert (
            is_ibkr_native_submitter_auto_wire_enabled(
                env={"TIER0_IBKR_NATIVE_SUBMITTER_ENABLED": truthy}
            )
            is True
        )

    transport_calls: list[dict[str, Any]] = []

    def _stub_factory(**kw: Any) -> _StubIbkrTransport:
        transport_calls.append(dict(kw))
        return _StubIbkrTransport()

    monkeypatch.setattr(
        "tier0_sota.live.ibkr_submitter.build_nautilus_ibkr_paper_transport",
        _stub_factory,
    )

    # Unset env -> PaperFarmCoordinator and auto_attach_native_submitter attach ZERO submitters.
    clients = {a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    farm_default = PaperFarmCoordinator(
        tmp_path / "unset_env", alpaca_clients=clients, auto_wire_ibkr_submitter=True
    )
    assert farm_default.ibkr.submitter is None
    assert farm_default.ibkr.auto_attach_native_submitter() is None
    assert transport_calls == []

    # 2. Explicit TIER0_IBKR_NATIVE_SUBMITTER_ENABLED=1 -> NEVER attaches in --observe/run_cycle
    #    (even with 1-arg PaperFarmCoordinator mock or direct PaperFarmCoordinator(dir)).
    monkeypatch.setenv("TIER0_IBKR_NATIVE_SUBMITTER_ENABLED", "1")
    obs_dir = tmp_path / "observe_env_on"
    obs_farm = PaperFarmCoordinator(obs_dir, alpaca_clients=clients)
    assert obs_farm.ibkr.submitter is None
    assert transport_calls == []

    class _FakeScanner:
        data_client = None

        def scan(self, *, top_k: int, output_path: Path) -> dict[str, Any]:
            doc = {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "top_k": top_k,
                "ranked_count": 0,
                "entries": [],
                "macro_regime": {"regime": 1},
            }
            output_path.write_text(json.dumps(doc), encoding="utf-8")
            return doc

    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(runner, "PaperFarmCoordinator", lambda _dir: obs_farm)
    monkeypatch.setattr(runner, "ibkr_health", lambda _adapter: True)
    monkeypatch.setattr(runner, "refresh_accounts", lambda *_a, **_kw: {})
    monkeypatch.setattr(runner.ExtremeMoverScanner, "from_env", lambda **_kw: _FakeScanner())
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda *_a, **_kw: True)
    monkeypatch.setattr(runner, "build_live_lane_preset_bundle", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        runner,
        "reconcile_staged_tv_presets_for_engine",
        lambda *_a, **_kw: {
            "schema_version": "1",
            "staged_alerts_evaluated": 0,
            "ready_for_operator_confirm_count": 0,
            "blocked_count": 0,
            "active_positions_count": 0,
            "adopted_external_positions_count": 0,
            "synthetic_offhours_trailed_count": 0,
            "peak_reverse_armed_count": 0,
            "rapid_reentry_ready_count": 0,
            "any_breaker_tripped": False,
        },
    )
    monkeypatch.setattr(runner, "refresh_tickets_from_paths", lambda **_kw: {"staged_count": 0})
    monkeypatch.setattr(
        runner,
        "aggregate_paper_farm_performance",
        lambda *_a, **_kw: {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "summary": {"tca_fills_count": 0},
            "paper_live_deployed": False,
            "per_lane": {},
        },
    )

    runner.run_cycle(obs_dir, top_k=5, pins=("NVDA",))
    assert obs_farm.ibkr.submitter is None
    assert transport_calls == []

    # 3. Explicit TIER0_IBKR_NATIVE_SUBMITTER_ENABLED=1 -> attaches in execution.run_execution
    #    (preserving 1-arg PaperFarmCoordinator mock compatibility & overnight_permission=False).
    exec_dir = tmp_path / "exec_env_on"
    exec_farm = PaperFarmCoordinator(exec_dir, alpaca_clients=clients)
    assert exec_farm.ibkr.submitter is None

    stop = threading.Event()
    stop.set()

    class _NoopStream:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def subscribe_trades(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def run(self) -> None:
            return

        def stop(self) -> None:
            pass

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "StockDataStream", _NoopStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda: SimpleNamespace(data_client=SimpleNamespace()),
    )
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: exec_farm)
    monkeypatch.setattr(exec_farm, "trade_update_streams", lambda: {})
    monkeypatch.setattr(execution, "refresh_accounts", lambda *_a, **_kw: {})

    publisher = Mock(spec=execution.ValkeyExecutionPublisher)
    execution.run_execution(exec_dir, stop=stop, valkey_publisher=publisher)
    assert exec_farm.ibkr.submitter is not None
    assert exec_farm.ibkr.submitter.account_id == acct
    assert exec_farm.ibkr.submitter.overnight_permission_verified is False
    assert len(transport_calls) == 1

    # Exercise the real paper supervisor with the same offline streams, including a
    # fresh submitter on the original journal. Neither a fill callback nor a journal
    # alone can tell us what remains at the broker.
    monkeypatch.setattr(eng, "classify_us_equity_session_et", lambda _: "RTH")
    for case, held, covered in (
        ("after_fill", 10, 10),
        ("restart", 10, 10),
        ("overnight_restart", 10, 0),
        ("manual", 7, 0),
        ("partial_fill", 4, 4),
        ("partial_stop", 10, 6),
    ):
        with subtests.test(case):
            root = tmp_path / case
            farm = PaperFarmCoordinator(root, alpaca_clients=clients)
            tr = _StubIbkrTransport()
            overnight = case == "overnight_restart"
            sub = farm.ibkr.attach_native_submitter(
                account_id=acct,
                transport=tr,
                overnight_permission_verified=overnight,
                synthetic_supervisor_armed=overnight,
            )
            tr.positions = [{"symbol": "SYNTH", "qty": held, "side": "LONG"}]
            if case != "manual":
                entry = _paper_read_entry(sub, overnight=overnight)
                assert entry["status"] == "ACCEPTED"
                sub.handle_order_event(
                    {
                        "client_order_id": "entry",
                        "status": "PARTIALLY_FILLED" if held < 10 else "FILLED",
                        "filled_qty": held,
                        "cum_filled_qty": held,
                        "exec_id": "fill",
                        "fill_price": 100,
                    }
                )
                if held == 10:
                    tr.open_orders = [o for o in tr.open_orders if o["is_exit"]]
                if case == "partial_stop":
                    tr.open_orders[0].update(leaves_qty=covered)
                if case == "restart":
                    # External reconciliation can recover the order without local tags.
                    tr.open_orders[0].pop("is_exit")
                if case != "after_fill":
                    sub = farm.ibkr.attach_native_submitter(account_id=acct, transport=tr)
            assert (len(sub._last_known_positions), sub.unprotected_shares_count) == (0, 0)
            sent = len(tr.submitted)
            monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _, current=farm: current)
            monkeypatch.setattr(farm, "trade_update_streams", lambda: {})
            execution.run_execution(root, stop=stop, valkey_publisher=publisher)
            assert (len(sub._last_known_positions), sub.unprotected_shares_count) == (
                1,
                held - covered,
            )
            assert len(tr.submitted) == sent and not tr.canceled
            status = farm.ibkr.broker_read_status()
            assert status["positions"] == {"SYNTH": held}
            assert status["native_covered_shares"] == covered
            assert status["unprotected_shares_count"] == held - covered
            assert status["last_account_response_utc"]
            assert status["over_stacked_stop_shares"] == (6 if held == 4 else 0)
            assert bool(status["over_stacked_since_utc"]) == (held == 4)
            assert status["result"] == (
                "CACHE_UNPROTECTED"
                if held > covered
                else "CACHE_SURPLUS"
                if held == 4
                else "CACHE_COVERED"
            )
            doc = json.loads((root / "paper_farm_execution_status.json").read_text())
            assert "ibkr_paper" in doc
            coverage = execution.build_lossless_coverage_record(
                farm,
                {},
                {},
                session="RTH",
                now_utc=datetime.now(UTC),
                last_feed_trade={},
                open_orders={},
            )
            assert coverage["ibkr_paper"] == status
            assert status["broker_verified"] is False
            assert status["broker_verified_at_utc"] is None
            assert status["counts_source"] == "NAUTILUS_CACHE"
            assert coverage["all_shares_protected"] is False
            assert coverage["natively_protected_shares"] == 0
            assert coverage["synthetically_supervised_shares"] == 0
            assert coverage["unprotected_shares_count"] == coverage["position_shares_total"] == 0
            stamped = datetime.fromisoformat(status["last_account_response_utc"])
            assert stamped == tr.broker_response_utc
            assert farm.ibkr.broker_read_status(now_utc=stamped + timedelta(seconds=179)) == status
            stale = farm.ibkr.broker_read_status(now_utc=stamped + timedelta(seconds=180))
            assert stale["result"] == "NOT_READ" and stale["positions"] is None
            assert stale["unprotected_shares_count"] is None

    _check_paper_read_faults(tmp_path, subtests)
    _check_paper_stop_snapshots(tmp_path, subtests)
    for boundary in ("same_side", "other_account", "fraction", "entry", "totals"):
        with subtests.test(boundary), pytest.MonkeyPatch.context() as patch:
            _check_paper_cache_boundary(tmp_path / boundary, boundary, patch)


def _paper_read_entry(
    sub: IbkrNativePaperSubmitter, *, overnight: bool = False, now: datetime | None = None
) -> dict[str, Any]:
    return sub.submit_entry(
        symbol="SYNTH",
        side="LONG",
        qty=10,
        limit_price=Decimal("100"),
        stop_price=Decimal("98"),
        stop_limit_price=Decimal("97"),
        session="OVERNIGHT" if overnight else "RTH",
        client_order_id="entry",
        now_utc=now or datetime(2026, 12, 21, 2 if overnight else 15, 30, tzinfo=UTC),
    )


def _check_paper_stop_snapshots(root: Path, subtests: pytest.Subtests) -> None:
    from concurrent.futures import ThreadPoolExecutor

    for case in (
        "observer_copy",
        "cancel_with_holding",
        "missing_accepted_entry",
        "missing_partial_entry",
        "flat_stop",
        "foreign_stop",
        "foreign_only",
        "before_read",
        "aged_read",
        "missing_stop",
    ):
        with subtests.test(case), ThreadPoolExecutor(max_workers=1) as pool:
            tr = _StubIbkrTransport()
            adapter = IbkrPaperAdapter(root / case)
            acct = _du_test_account("6290001")
            sub = adapter.attach_native_submitter(account_id=acct, transport=tr)

            def read(adapter: IbkrPaperAdapter = adapter) -> dict[str, Any]:
                assert adapter.submitter is not None
                adapter.submitter.read_requested.set()
                pending = adapter.schedule_broker_read(pool)
                assert pending is not None
                pending.result(timeout=5)
                return adapter.broker_read_status()

            if case == "observer_copy":
                tr.positions = [{"symbol": "SYNTH", "qty": 7}]
                good = read()
                assert good["result"] == "CACHE_UNPROTECTED"
                stamped = datetime.fromisoformat(good["last_account_response_utc"])
                assert adapter.write_status(now_utc=stamped)["ibkr_paper"] == good
                observer = IbkrPaperAdapter(root / case)
                for age in (45, 90, 135, 181):
                    doc = observer.write_status(
                        observation=True, equity=None, now_utc=stamped + timedelta(seconds=age)
                    )
                    snapshot = doc["ibkr_paper"]
                    if age < 180:
                        assert snapshot == good
                    else:
                        assert snapshot["result"] == "NOT_READ" and snapshot["positions"] is None
                        assert (
                            snapshot["last_account_response_utc"]
                            == good["last_account_response_utc"]
                        )
                continue
            if case in ("before_read", "aged_read"):
                now = datetime(2026, 12, 21, 15, 30, tzinfo=UTC)
                if case == "aged_read":
                    assert read()["result"] == "CACHE_COVERED"
                    stamp = (now - timedelta(seconds=181)).isoformat()
                    sub.last_good_read.update(cache_read_utc=stamp, last_account_response_utc=stamp)
                assert adapter.broker_read_status(now_utc=now)["result"] == "NOT_READ"
                result = _paper_read_entry(sub, now=now)
                assert result["admitted"] and "IBKR_BROKER_STATE_UNAVAILABLE" in result["tags"]
                assert sub.counters["ibkr_broker_state_unavailable_total"] == 1
                continue
            if case in ("cancel_with_holding", "missing_accepted_entry", "missing_partial_entry"):
                tr.positions = [{"symbol": "SYNTH", "qty": 7}]
                assert read()["unprotected_shares_count"] == 7
                assert _paper_read_entry(sub)["admitted"]
                stop_id = tr.open_orders[1]["client_order_id"]
                partial = case == "missing_partial_entry"
                if partial:
                    sub.handle_order_event(
                        {"client_order_id": "entry", "status": "PARTIALLY_FILLED", "filled_qty": 4}
                    )
                # rc10 resolves a missing Accepted as Rejected and a partial as Canceled.
                status = "REJECTED" if case == "missing_accepted_entry" else "CANCELED"
                sub.handle_order_event({"client_order_id": "entry", "status": status})
                if partial:
                    assert not tr.canceled and sub._armed_protections["SYNTH"]["qty"] == 4
                else:
                    assert [cid for cid, _ in tr.canceled] == [stop_id]
                    assert "SYNTH" not in sub._armed_protections
                continue
            assert _paper_read_entry(sub)["admitted"]
            if case == "flat_stop":
                assert read()["result"] == "CACHE_COVERED"  # Entry is still working.
                tr.open_orders = tr.open_orders[1:]
                surplus = read()
                assert (
                    surplus["result"] == "CACHE_SURPLUS"
                    and surplus["over_stacked_stop_shares"] == 10
                )
                assert surplus["over_stacked_since_utc"]
                assert read()["over_stacked_since_utc"] == surplus["over_stacked_since_utc"]
                continue
            tr.positions = [{"symbol": "SYNTH", "qty": 10}]
            stop = tr.open_orders[1]
            tr.open_orders = [stop]
            if case in ("foreign_stop", "foreign_only"):
                sub = adapter.attach_native_submitter(account_id=acct, transport=tr)
                stop.update(strategy_id="EXTERNAL", is_exit=None, tags=[])
                assert read()["native_covered_shares"] == 10
                foreign = dict(stop, client_order_id="foreign", venue_order_id="other")
                if case == "foreign_only":
                    foreign["is_exit"] = True  # Even an explicit exit needs journal ownership.
                tr.open_orders = [foreign] if case == "foreign_only" else [stop, foreign]
                seen = read()
                assert seen["native_covered_shares"] == (0 if case == "foreign_only" else 10)
                assert seen["over_stacked_stop_shares"] == 10 and seen["over_stacked_since_utc"]
                if case == "foreign_only":
                    assert seen["unprotected_shares_count"] == 10
                else:
                    assert seen["result"] == "CACHE_SURPLUS"
                continue
            assert read()["result"] == "CACHE_COVERED"
            tr.open_orders = []
            sub.handle_order_event(
                {"client_order_id": stop["client_order_id"], "status": "REJECTED"}
            )
            assert read()["unprotected_shares_count"] == 10


def _check_paper_read_faults(root: Path, subtests: pytest.Subtests) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with subtests.test("order_burst"), ThreadPoolExecutor(max_workers=1) as pool:
        tr = _StubIbkrTransport()
        adapter = IbkrPaperAdapter(root / "order_burst")
        sub = adapter.attach_native_submitter(account_id=_du_test_account(), transport=tr)
        tr.positions = [{"symbol": "MANUAL", "qty": 7}]
        first = adapter.schedule_broker_read(pool)
        assert first is not None
        first.result(timeout=5)
        good = adapter.broker_read_status()
        assert good["unprotected_shares_count"] == 7

        with subtests.test("document_time"):
            read_at = datetime.fromisoformat(sub.last_good_read["cache_read_utc"])
            boundary = read_at - timedelta(seconds=5)
            assert adapter.broker_read_status(now_utc=boundary) == good
            earlier = adapter.broker_read_status(now_utc=boundary - timedelta(microseconds=1))
            assert earlier["result"] == "NOT_READ"
            assert earlier["positions"] is None and earlier["unprotected_shares_count"] is None

        def interrupted() -> list[dict[str, Any]]:
            sub.handle_order_event({"client_order_id": "external", "status": "FILLED"})
            return []

        sub.read_requested.set()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tr, "fetch_positions", interrupted)
            for _ in range(3):
                future = adapter.schedule_broker_read(pool)
                assert future is not None
                future.result(timeout=5)
                assert adapter.broker_read_status() == good
                assert sub.last_read_fault is None and sub.read_requested.is_set()
        # Use the same simulated RTH clock for the entry and its retained snapshot.
        now = datetime(2026, 12, 21, 15, 30, tzinfo=UTC)
        sub.last_good_read.update(
            cache_read_utc=now.isoformat(), last_account_response_utc=now.isoformat()
        )
        entry = _paper_read_entry(sub, now=now)
        assert entry["admitted"] and "IBKR_BROKER_STATE_UNAVAILABLE" in entry["tags"]
        assert sub.counters["ibkr_broker_state_unavailable_total"] == 1
        tr.positions = []
        retry = adapter.schedule_broker_read(pool)
        assert retry is not None
        retry.result(timeout=5)
        assert adapter.broker_read_status()["positions"] == {}
        assert adapter.schedule_broker_read(pool) is None

    for case in ("no_response", "old_response"):
        with subtests.test(case), ThreadPoolExecutor(max_workers=1) as pool:
            tr = _StubIbkrTransport()
            adapter = IbkrPaperAdapter(root / case)
            sub = adapter.attach_native_submitter(account_id=_du_test_account(), transport=tr)
            tr.broker_response_utc = (
                None if case == "no_response" else datetime.now(UTC) - timedelta(seconds=181)
            )
            future = adapter.schedule_broker_read(pool)
            assert future is not None
            future.result(timeout=5)
            missing = adapter.broker_read_status()
            assert missing["result"] == "NOT_READ" and missing["positions"] is None
            assert missing["last_account_response_utc"] is None and sub.last_read_fault
            tr.broker_response_utc = datetime.now(UTC)
            sub.read_requested.set()
            future = adapter.schedule_broker_read(pool)
            assert future is not None
            future.result(timeout=5)
            assert adapter.broker_read_status()["result"] == "CACHE_COVERED"
            assert sub.last_read_fault is None

    for fault in (
        "IBKR_UNPROTECTED_SHARES_HOLD",
        "IBKR_OVER_STACKED_NATIVE_STOPS_HOLD",
        "IBKR_BROKER_STATE_UNAVAILABLE",
        "IBKR_TRANSPORT_DISCONNECTED",
        "IBKR_ENTITLEMENT_FAULT_354",
    ):
        with subtests.test(fault):
            tr = _StubIbkrTransport()
            adapter = IbkrPaperAdapter(root / fault)
            sub = adapter.attach_native_submitter(account_id=_du_test_account(), transport=tr)
            sub.unprotected_shares_count = int(fault == "IBKR_UNPROTECTED_SHARES_HOLD")
            sub.over_stacked_stop_shares = int(fault == "IBKR_OVER_STACKED_NATIVE_STOPS_HOLD")
            sub.last_read_fault = "FAILED" if fault == "IBKR_BROKER_STATE_UNAVAILABLE" else None
            tr.connected = fault != "IBKR_TRANSPORT_DISCONNECTED"
            sub.entitlement_fault = fault == "IBKR_ENTITLEMENT_FAULT_354"
            if not tr.connected or sub.entitlement_fault:
                assert not sub.is_ready() and sub.block_reason() == fault
                assert _paper_read_entry(sub)["reason"] == fault and not tr.submitted
            else:
                assert sub.is_ready() and sub.block_reason() is None
                result = _paper_read_entry(sub)
                assert result["admitted"] and fault in result["tags"]
                assert fault in tr.submitted[0][0].tags
                assert _paper_read_entry(sub)["idempotent_replay"]
                assert sub.counters[f"{fault.lower()}_total"] == 1

    for case in (
        "failed",
        "disconnected_empty",
        "timeout",
        "two_reads",
        "other_lane_exit",
        "event",
        "timer",
    ):
        with subtests.test(case), ThreadPoolExecutor(max_workers=2) as pool:
            adapter = IbkrPaperAdapter(root / case)
            tr = _StubIbkrTransport()
            tr.positions = [{"symbol": "MANUAL", "qty": 7}]
            sub = adapter.attach_native_submitter(account_id=_du_test_account(), transport=tr)
            assert adapter.broker_read_status()["unprotected_shares_count"] is None
            first = adapter.schedule_broker_read(pool)
            assert first is not None
            first.result(timeout=5)
            good = adapter.broker_read_status()
            assert good["unprotected_shares_count"] == 7
            assert adapter.schedule_broker_read(pool) is None
            started, release = threading.Event(), threading.Event()

            def fetch(
                which: str = case,
                started: threading.Event = started,
                release: threading.Event = release,
                tr: _StubIbkrTransport = tr,
            ) -> list[dict[str, Any]]:
                started.set()
                if which == "failed":
                    raise RuntimeError("unavailable")
                if which == "disconnected_empty":
                    tr.connected = False
                if which in ("two_reads", "other_lane_exit", "timeout"):
                    assert release.wait(5)
                return []

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(tr, "fetch_positions", Mock(side_effect=fetch))
                if case == "timer":
                    patch.setattr(adapter, "_next_read", 0.0)
                else:
                    sub.handle_order_event({"client_order_id": "external", "status": "FILLED"})
                future = adapter.schedule_broker_read(pool)
                assert future is not None
                try:
                    assert started.wait(2)
                    if case == "two_reads":
                        assert adapter.schedule_broker_read(pool) is None
                    if case == "other_lane_exit":
                        lane = _FakeTradingClient()
                        guard = Mock(
                            lifecycle_closed=False, triggered=True, last_price=Decimal("12")
                        )
                        guard.on_price.side_effect = lambda *_a, lane=lane, **_kw: (
                            lane.submit_order("sell")
                        )
                        assert execution.advance_guard_exit(guard, "RTH")
                        assert lane.submitted_requests == ["sell"] and not future.done()
                    if case == "timeout":
                        patch.setattr(adapter, "_read_deadline", 0.0)
                        assert adapter.schedule_broker_read(pool) is None
                        assert adapter.broker_read_status()["result"] == "NOT_READ"
                finally:
                    release.set()
                future.result(timeout=5)
            result = adapter.broker_read_status()
            if case in ("failed", "disconnected_empty", "timeout"):
                assert result["result"] == "NOT_READ" and result["unprotected_shares_count"] is None
                assert result["last_account_response_utc"] == good["last_account_response_utc"]
                assert sub.unprotected_shares_count == 7 and sub.last_read_fault
                tr.connected = True
                assert sub.is_ready() and sub.block_reason() is None
                entry = _paper_read_entry(sub)
                assert entry["admitted"]
                assert "IBKR_BROKER_STATE_UNAVAILABLE" in entry["tags"]
            else:
                assert result["result"] == "CACHE_COVERED" and result["positions"] == {}


def test_r6_early_session_non_inverse_entry_falls_through_to_alpaca_when_ibkr_submitter_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R6: 20:00-21:00 ET EARLY non-inverse entry cleanly routes to Alpaca when submitter OFF."""
    monkeypatch.delenv("TIER0_IBKR_NATIVE_SUBMITTER_ENABLED", raising=False)
    mon_2030_et = datetime(2026, 12, 8, 1, 30, tzinfo=UTC)  # Mon Dec 7 20:30 ET (EARLY)
    clients = {a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    assert farm.ibkr.submitter is None
    # IBKR gateway health probe may report ready=True while native submitter remains OFF.
    farm.ibkr.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=mon_2030_et
    )
    assert farm.ibkr.is_gateway_ready(now_utc=mon_2030_et) is True

    # Profile/trail helper normalizes EARLY cleanly without ValueError.
    trail_early = compute_symbol_min_trailing_pct(
        price=Decimal("140.00"),
        natr_pct=Decimal("0.02"),
        session="EARLY",
        symbol="NVDA",
        side="LONG",
    )
    assert Decimal("0") < trail_early <= rk.MAX_STOP_LOSS_PCT

    entry = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "side": "BUY",
        "session": "EARLY",
        "last_price": 140.0,
        "natr_pct": 0.02,
        "rvol_normalized": 3.5,
        "extreme_mover_eligible": True,
        "overnight_tradable": True,
        "playback_event_count": 12,
        "n_ignition_events": 10,
        "n_reconcile_events": 2,
        "ignition_1r_hit_rate": 0.72,
        "ignition_stop_survival_rate": 0.85,
        "mtf_alignment_score": 82.0,
        "intervals_available_count": 5,
    }
    rows = {"NVDA": entry}

    # 1. route_situations assigns an active Alpaca paper lane (never IBKR_DU_4002 / RouteHold).
    plan = farm.route_situations(
        entry,
        rows,
        macro_regime=1,
        session="EARLY",
        ibkr_ready=True,
        now_s=mon_2030_et.timestamp(),
    )
    assert plan is not None
    assert not isinstance(plan, tuple)
    assert getattr(plan, "account", None) in ALPACA_LANE_PROFILES
    assert getattr(plan, "account", None) != IBKR_PAPER_ACCOUNT
    assert getattr(plan, "symbol", None) == "NVDA"
    assert getattr(plan, "side", None) == "LONG"

    # 2. dispatch_movers submits cleanly to the selected Alpaca paper lane with zero IBKR orders.
    routed = farm.dispatch_movers([entry], macro_regime=1, session="EARLY", now_utc=mon_2030_et)
    assert len(routed) == 1
    rec = routed[0]
    assert rec["account"] in ALPACA_LANE_PROFILES
    assert rec["account"] != IBKR_PAPER_ACCOUNT
    assert rec["symbol"] == "NVDA"
    assert rec["side"] == "LONG"
    assert len(clients[rec["account"]].submitted_requests) == 1
    submitted_req = clients[rec["account"]].submitted_requests[0]
    assert submitted_req.extended_hours is True


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["b_already_filled", "b_still_working"])
def test_p1f_two_entry_same_symbol_rth_late_fill_preserves_sibling_stop_and_coverage(
    tmp_path: Path,
    side: rk.Side,
    ordering: str,
) -> None:
    """P1-F: 2-entry same-symbol RTH late fill never cancels sibling STOP or regresses coverage."""
    acct = _du_test_account("7788996")
    rth_now = datetime(2026, 12, 7, 15, 30, tzinfo=UTC)  # Monday 10:30 ET (RTH)
    run_dir = tmp_path / f"p1f_{side}_{ordering}"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=run_dir,
        duckdb_path=run_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )

    limit_price = Decimal("140.00")
    if side == "LONG":
        stop_price = Decimal("136.50")
        stop_limit_price = Decimal("136.00")
        exit_order_side = "SELL"
    else:
        stop_price = Decimal("143.50")
        stop_limit_price = Decimal("144.00")
        exit_order_side = "BUY"

    # 1. Entry A (qty 10) admitted with native STOP_A (qty 10).
    cid_a = f"cid-p1f-{side.lower()}-{ordering}-a"
    entry_a = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=10,
        limit_price=limit_price,
        stop_price=stop_price,
        stop_limit_price=stop_limit_price,
        session="RTH",
        client_order_id=cid_a,
        now_utc=rth_now,
    )
    assert entry_a["admitted"] is True
    orig_stop_a = str(sub._armed_protections["NVDA"]["client_order_id"])

    # 2. Entry A gets 0-fill CANCELED -> cancels STOP_A & releases symbol lock.
    sub.handle_order_event(
        {
            "client_order_id": cid_a,
            "status": "CANCELED",
            "filled_qty": 0.0,
            "cum_filled_qty": 0.0,
            "ts_utc": (rth_now + timedelta(seconds=1)).isoformat(),
        }
    )
    assert any(c_cid == orig_stop_a for c_cid, _ in transport.canceled)
    assert lock.snapshot().get("NVDA") is None
    assert "NVDA" not in sub._armed_protections

    # 3. Entry B (same symbol, qty 5) admitted with valid native STOP_B (qty 5).
    cid_b = f"cid-p1f-{side.lower()}-{ordering}-b"
    entry_b = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=5,
        limit_price=limit_price,
        stop_price=stop_price,
        stop_limit_price=stop_limit_price,
        session="RTH",
        client_order_id=cid_b,
        now_utc=rth_now + timedelta(seconds=2),
    )
    assert entry_b["admitted"] is True
    stop_b = str(sub._armed_protections["NVDA"]["client_order_id"])
    assert stop_b != orig_stop_a
    assert any(
        str(o.get("client_order_id")) == stop_b and int(o.get("qty") or 0) == 5
        for o in transport.open_orders
    )

    if ordering == "b_already_filled":
        # Entry B fills 5 shares before Entry A's late fill arrives.
        rec_b = sub.reconcile_broker_state(
            open_orders=transport.fetch_open_orders(),
            all_orders=[{"client_order_id": cid_b, "status": "FILLED", "filled_qty": 5.0}],
            executions=[
                {
                    "exec_id": f"EXEC-P1F-{side}-{ordering}-B1",
                    "client_order_id": cid_b,
                    "venue_order_id": "IB-P1F-B1",
                    "symbol": "NVDA",
                    "side": side,
                    "filled_qty": 5.0,
                    "fill_price": 140.00,
                    "commission_usd": 0.35,
                    "session": "RTH",
                    "exec_time_utc": (rth_now + timedelta(seconds=3)).isoformat(),
                }
            ],
            positions=[{"symbol": "NVDA", "side": side, "qty": 5}],
            now_utc=rth_now + timedelta(seconds=3),
        )
        assert rec_b["native_covered_shares"] == 5
        assert rec_b["unprotected_shares_count"] == 0
        assert rec_b["over_stacked_stop_shares"] == 0

        # Entry A late-fills 3 shares (total broker position = 8).
        rec_both = sub.reconcile_broker_state(
            open_orders=transport.fetch_open_orders(),
            all_orders=[
                {"client_order_id": cid_a, "status": "CANCELED", "filled_qty": 3.0},
                {"client_order_id": cid_b, "status": "FILLED", "filled_qty": 5.0},
            ],
            executions=[
                {
                    "exec_id": f"EXEC-P1F-{side}-{ordering}-A1",
                    "client_order_id": cid_a,
                    "venue_order_id": "IB-P1F-A1",
                    "symbol": "NVDA",
                    "side": side,
                    "filled_qty": 3.0,
                    "fill_price": 139.95,
                    "commission_usd": 0.35,
                    "session": "RTH",
                    "exec_time_utc": (rth_now + timedelta(seconds=4)).isoformat(),
                }
            ],
            positions=[{"symbol": "NVDA", "side": side, "qty": 8}],
            now_utc=rth_now + timedelta(seconds=4),
        )
    else:
        # Entry B is still working (0 filled) when Entry A late-fills 3 shares.
        sub.handle_order_event(
            {
                "client_order_id": cid_a,
                "status": "PARTIALLY_FILLED",
                "filled_qty": 3.0,
                "cum_filled_qty": 3.0,
                "exec_id": f"EXEC-P1F-{side}-{ordering}-A1",
                "ts_utc": (rth_now + timedelta(seconds=3)).isoformat(),
            }
        )
        # Immediately verify Entry B's STOP 5 was NOT canceled and armed coverage stays 8.
        assert all(c_cid != stop_b for c_cid, _ in transport.canceled)
        assert sub._armed_protections["NVDA"]["qty"] == 8
        assert stop_b in set(sub._armed_protections["NVDA"].get("client_order_ids") or ())

        # Entry B then fills its 5 shares -> total broker position = 8.
        rec_both = sub.reconcile_broker_state(
            open_orders=transport.fetch_open_orders(),
            all_orders=[
                {"client_order_id": cid_a, "status": "CANCELED", "filled_qty": 3.0},
                {"client_order_id": cid_b, "status": "FILLED", "filled_qty": 5.0},
            ],
            executions=[
                {
                    "exec_id": f"EXEC-P1F-{side}-{ordering}-B1",
                    "client_order_id": cid_b,
                    "venue_order_id": "IB-P1F-B1",
                    "symbol": "NVDA",
                    "side": side,
                    "filled_qty": 5.0,
                    "fill_price": 140.00,
                    "commission_usd": 0.35,
                    "session": "RTH",
                    "exec_time_utc": (rth_now + timedelta(seconds=4)).isoformat(),
                }
            ],
            positions=[{"symbol": "NVDA", "side": side, "qty": 8}],
            now_utc=rth_now + timedelta(seconds=4),
        )

    # Assert Entry B's STOP 5 was NEVER canceled and both working stops cover all 8 shares.
    assert all(c_cid != stop_b for c_cid, _ in transport.canceled)
    open_exit_stops = [
        o for o in transport.open_orders if o.get("is_exit") is True and o.get("symbol") == "NVDA"
    ]
    assert len(open_exit_stops) == 2
    assert {str(o["client_order_id"]): int(o["qty"]) for o in open_exit_stops}[stop_b] == 5
    late_stop_a_3 = next(
        str(o["client_order_id"]) for o in open_exit_stops if str(o["client_order_id"]) != stop_b
    )
    assert {str(o["client_order_id"]): int(o["qty"]) for o in open_exit_stops}[late_stop_a_3] == 3
    assert all(str(o["side"]) == exit_order_side for o in open_exit_stops)
    assert sub._orders_by_cid[late_stop_a_3]["parent_entry_cid"] == cid_a
    assert sub._orders_by_cid[stop_b]["parent_entry_cid"] == cid_b

    # Armed protection summary never regresses below combined 8-share coverage.
    assert sub._armed_protections["NVDA"]["qty"] == 8
    assert set(sub._armed_protections["NVDA"].get("client_order_ids") or ()) == {
        stop_b,
        late_stop_a_3,
    }
    assert rec_both["native_covered_shares"] == 8
    assert rec_both["unprotected_shares_count"] == 0
    assert rec_both["over_stacked_stop_shares"] == 0
    assert sub.counters["late_fill_rearm_faults"] == 0
    assert sub.is_ready(now_utc=rth_now + timedelta(seconds=4)) is True
    assert sub.block_reason(now_utc=rth_now + timedelta(seconds=4)) is None

    # Subsequent reconcile pass stays clean with 0 unprotected shares and 0 over-stacked stops.
    rec_followup = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": 8}],
        now_utc=rth_now + timedelta(seconds=5),
    )
    assert rec_followup["native_covered_shares"] == 8
    assert rec_followup["unprotected_shares_count"] == 0
    assert rec_followup["over_stacked_stop_shares"] == 0
    assert sub.is_ready(now_utc=rth_now + timedelta(seconds=5)) is True

    # Incremental 2nd late-fill chunk (+2 on Entry A -> A=5, B=5, total=10) replaces ONLY A's
    # 3-share LATE_STOP with A's 5-share LATE_STOP while leaving Entry B's STOP 5 untouched.
    rec_chunk2 = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[
            {"client_order_id": cid_a, "status": "CANCELED", "filled_qty": 5.0},
            {"client_order_id": cid_b, "status": "FILLED", "filled_qty": 5.0},
        ],
        executions=[
            {
                "exec_id": f"EXEC-P1F-{side}-{ordering}-A2",
                "client_order_id": cid_a,
                "venue_order_id": "IB-P1F-A1",
                "symbol": "NVDA",
                "side": side,
                "filled_qty": 2.0,
                "fill_price": 139.90,
                "commission_usd": 0.35,
                "session": "RTH",
                "exec_time_utc": (rth_now + timedelta(seconds=6)).isoformat(),
            }
        ],
        positions=[{"symbol": "NVDA", "side": side, "qty": 10}],
        now_utc=rth_now + timedelta(seconds=6),
    )
    assert any(c_cid == late_stop_a_3 for c_cid, _ in transport.canceled)
    assert all(c_cid != stop_b for c_cid, _ in transport.canceled)
    open_exit_stops_2 = [
        o for o in transport.open_orders if o.get("is_exit") is True and o.get("symbol") == "NVDA"
    ]
    assert len(open_exit_stops_2) == 2
    assert sum(int(o["qty"]) for o in open_exit_stops_2) == 10
    assert sub._armed_protections["NVDA"]["qty"] == 10
    assert rec_chunk2["native_covered_shares"] == 10
    assert rec_chunk2["unprotected_shares_count"] == 0
    assert rec_chunk2["over_stacked_stop_shares"] == 0
    assert sub.is_ready(now_utc=rth_now + timedelta(seconds=6)) is True


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("mode", ["synthetic", "native"])
def test_p1g_closed_position_reentry_retires_stale_protection_and_clamps_exit_qty(
    tmp_path: Path,
    side: rk.Side,
    mode: str,
) -> None:
    """P1-G: Entry A(10)->close->flat->Entry B(5) retires Entry A so protection & exit qty == 5."""
    acct = _du_test_account("7788997")
    if mode == "synthetic":
        session = "OVERNIGHT"
        now = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)  # Sunday 21:10 ET (OVERNIGHT)
    else:
        session = "RTH"
        now = datetime(2026, 12, 7, 15, 30, tzinfo=UTC)  # Monday 10:30 ET (RTH)

    run_dir = tmp_path / f"p1g_{side}_{mode}"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=run_dir,
        duckdb_path=run_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    if mode == "synthetic":
        assert sub.heartbeat_synthetic_supervisor(now_utc=now) is not None

    limit_price = Decimal("140.00")
    if side == "LONG":
        stop_price = Decimal("136.50")
        stop_limit_price = Decimal("136.00")
        trigger_mark = Decimal("136.25")
        exit_side: rk.Side = "SHORT"
        broker_exit_side = "SELL"
        pos_sign = 1
    else:
        stop_price = Decimal("143.50")
        stop_limit_price = Decimal("144.00")
        trigger_mark = Decimal("143.75")
        exit_side = "LONG"
        broker_exit_side = "BUY"
        pos_sign = -1

    # 1. Entry A (10 sh) fills & is protected (synthetic OVERNIGHT or native RTH STOP).
    cid_a = f"cid-p1g-{side.lower()}-{mode}-a"
    entry_a = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=10,
        limit_price=limit_price,
        stop_price=stop_price,
        stop_limit_price=stop_limit_price,
        session=session,
        client_order_id=cid_a,
        now_utc=now,
    )
    assert entry_a["admitted"] is True
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_a
    ]
    rec_a = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid_a, "status": "FILLED", "filled_qty": 10.0}],
        executions=[
            {
                "exec_id": f"EXEC-P1G-{side}-{mode}-A",
                "client_order_id": cid_a,
                "venue_order_id": str(entry_a.get("broker_order_id") or "IB-P1G-A"),
                "symbol": "NVDA",
                "side": side,
                "filled_qty": 10.0,
                "fill_price": 140.00,
                "commission_usd": 0.35,
                "session": session,
                "exec_time_utc": (now + timedelta(seconds=1)).isoformat(),
            }
        ],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 10}],
        now_utc=now + timedelta(seconds=1),
    )
    assert rec_a["unprotected_shares_count"] == 0
    assert rec_a["over_stacked_stop_shares"] == 0
    assert sub._armed_protections["NVDA"]["qty"] == 10
    if mode == "synthetic":
        assert rec_a["enforceable_managed_covered_shares"] == 10
        assert sub._armed_protections["NVDA"]["synthetic_qty"] == 10
    else:
        assert rec_a["native_covered_shares"] == 10

    # 2. Exit / native stop fills 10 sh -> broker flat -> CrossLaneSymbolLock.reconcile({}).
    if mode == "synthetic":
        exit_a_cid = f"cid-p1g-{side.lower()}-{mode}-exit-a"
        exit_a = sub.trigger_synthetic_protective_exit(
            symbol="NVDA",
            mark_price=trigger_mark,
            session="OVERNIGHT",
            now_utc=now + timedelta(seconds=2),
            client_order_id=exit_a_cid,
        )
        assert exit_a["admitted"] is True
        assert exit_a["triggered"] is True
        assert exit_a["qty"] == 10
        assert exit_a["side"] == exit_side
        close_cid = exit_a_cid
        close_vid = str(exit_a.get("broker_order_id") or "IB-P1G-EXITA")
    else:
        close_cid = str(sub._armed_protections["NVDA"]["client_order_id"])
        close_vid = str(sub._armed_protections["NVDA"].get("venue_order_id") or "IB-P1G-STOPA")

    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != close_cid
    ]
    rec_flat = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[{"client_order_id": close_cid, "status": "FILLED", "filled_qty": 10.0}],
        executions=[
            {
                "exec_id": f"EXEC-P1G-{side}-{mode}-CLOSE-A",
                "client_order_id": close_cid,
                "venue_order_id": close_vid,
                "symbol": "NVDA",
                "side": exit_side,
                "filled_qty": 10.0,
                "fill_price": float(stop_price),
                "commission_usd": 0.35,
                "session": session,
                "exec_time_utc": (now + timedelta(seconds=3)).isoformat(),
            }
        ],
        positions=[],
        now_utc=now + timedelta(seconds=3),
    )
    lock.reconcile({})
    assert rec_flat["unprotected_shares_count"] == 0
    assert rec_flat["over_stacked_stop_shares"] == 0
    assert "NVDA" not in sub._armed_protections
    assert "NVDA" not in sub._armed_protections_by_entry
    assert lock.snapshot().get("NVDA") is None

    # 3. Entry B (5 sh) fills on same symbol -> armed protection qty MUST be 5 (NOT 15).
    cid_b = f"cid-p1g-{side.lower()}-{mode}-b"
    entry_b = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=5,
        limit_price=limit_price,
        stop_price=stop_price,
        stop_limit_price=stop_limit_price,
        session=session,
        client_order_id=cid_b,
        now_utc=now + timedelta(seconds=4),
    )
    assert entry_b["admitted"] is True
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_b
    ]
    rec_b = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid_b, "status": "FILLED", "filled_qty": 5.0}],
        executions=[
            {
                "exec_id": f"EXEC-P1G-{side}-{mode}-B",
                "client_order_id": cid_b,
                "venue_order_id": str(entry_b.get("broker_order_id") or "IB-P1G-B"),
                "symbol": "NVDA",
                "side": side,
                "filled_qty": 5.0,
                "fill_price": 140.05,
                "commission_usd": 0.35,
                "session": session,
                "exec_time_utc": (now + timedelta(seconds=5)).isoformat(),
            }
        ],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 5}],
        now_utc=now + timedelta(seconds=5),
    )
    assert rec_b["unprotected_shares_count"] == 0
    assert rec_b["over_stacked_stop_shares"] == 0
    assert sub._armed_protections["NVDA"]["qty"] == 5
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}

    if mode == "synthetic":
        assert sub._armed_protections["NVDA"]["synthetic_qty"] == 5
        assert rec_b["enforceable_managed_covered_shares"] == 5

        # Triggering synthetic protective exit submits exact qty=5 (ends flat, NEVER flips to 10).
        exit_b_cid = f"cid-p1g-{side.lower()}-{mode}-exit-b"
        exit_b = sub.trigger_synthetic_protective_exit(
            symbol="NVDA",
            mark_price=trigger_mark,
            session="OVERNIGHT",
            now_utc=now + timedelta(seconds=6),
            client_order_id=exit_b_cid,
        )
        assert exit_b["admitted"] is True
        assert exit_b["triggered"] is True
        assert exit_b["qty"] == 5
        assert exit_b["side"] == exit_side
        last_order, _last_contract, _last_acct, last_is_exit = transport.submitted[-1]
        assert last_is_exit is True
        assert int(last_order.quantity) == 5
        assert str(last_order.side).rsplit(".", 1)[-1] == broker_exit_side

        # Once Exit B fills and broker reconciles flat, armed record is retired cleanly.
        transport.open_orders = [
            o for o in transport.open_orders if str(o.get("client_order_id") or "") != exit_b_cid
        ]
        rec_end_flat = sub.reconcile_broker_state(
            open_orders=transport.fetch_open_orders(),
            all_orders=[{"client_order_id": exit_b_cid, "status": "FILLED", "filled_qty": 5.0}],
            executions=[
                {
                    "exec_id": f"EXEC-P1G-{side}-{mode}-CLOSE-B",
                    "client_order_id": exit_b_cid,
                    "venue_order_id": str(exit_b.get("broker_order_id") or "IB-P1G-EXITB"),
                    "symbol": "NVDA",
                    "side": exit_side,
                    "filled_qty": 5.0,
                    "fill_price": float(stop_price),
                    "commission_usd": 0.35,
                    "session": session,
                    "exec_time_utc": (now + timedelta(seconds=7)).isoformat(),
                }
            ],
            positions=[],
            now_utc=now + timedelta(seconds=7),
        )
        assert rec_end_flat["unprotected_shares_count"] == 0
        assert "NVDA" not in sub._armed_protections
        assert "NVDA" not in sub._armed_protections_by_entry
    else:
        assert rec_b["native_covered_shares"] == 5
        open_exit_stops = [
            o
            for o in transport.open_orders
            if o.get("is_exit") is True and o.get("symbol") == "NVDA"
        ]
        assert len(open_exit_stops) == 1
        assert int(open_exit_stops[0]["qty"]) == 5
        assert str(open_exit_stops[0]["side"]) == broker_exit_side
        assert (
            sub._orders_by_cid[str(open_exit_stops[0]["client_order_id"])]["parent_entry_cid"]
            == cid_b
        )


@pytest.mark.parametrize("pos_side", ["LONG", "SHORT"])
def test_p1g_wrong_side_stale_armed_record_refused_and_synthetic_exit_clamped(
    tmp_path: Path,
    pos_side: rk.Side,
) -> None:
    """P1-G guard: wrong-side stale armed records refused; exit qty clamped to live position."""
    acct = _du_test_account("7788998")
    now = datetime(2026, 12, 7, 2, 10, tzinfo=UTC)  # Sunday 21:10 ET (OVERNIGHT)
    run_dir = tmp_path / f"p1g_guard_{pos_side}"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=run_dir,
        duckdb_path=run_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    assert sub.heartbeat_synthetic_supervisor(now_utc=now) is not None

    limit_price = Decimal("140.00")
    if pos_side == "LONG":
        stop_price = Decimal("136.50")
        stop_limit_price = Decimal("136.00")
        trigger_mark = Decimal("136.25")
        required_exit_side: rk.Side = "SHORT"
        wrong_exit_side: rk.Side = "LONG"
        broker_exit_side = "SELL"
        pos_sign = 1
    else:
        stop_price = Decimal("143.50")
        stop_limit_price = Decimal("144.00")
        trigger_mark = Decimal("143.75")
        required_exit_side = "LONG"
        wrong_exit_side = "SHORT"
        broker_exit_side = "BUY"
        pos_sign = -1

    # 1. Open live 5-share position in OVERNIGHT.
    cid_live = f"cid-p1g-guard-{pos_side.lower()}-live"
    entry = sub.submit_entry(
        symbol="NVDA",
        side=pos_side,
        qty=5,
        limit_price=limit_price,
        stop_price=stop_price,
        stop_limit_price=stop_limit_price,
        session="OVERNIGHT",
        client_order_id=cid_live,
        now_utc=now,
    )
    assert entry["admitted"] is True
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_live
    ]
    rec = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[{"client_order_id": cid_live, "status": "FILLED", "filled_qty": 5.0}],
        executions=[
            {
                "exec_id": f"EXEC-P1G-GUARD-{pos_side}-1",
                "client_order_id": cid_live,
                "venue_order_id": str(entry.get("broker_order_id") or "IB-P1G-G1"),
                "symbol": "NVDA",
                "side": pos_side,
                "filled_qty": 5.0,
                "fill_price": 140.00,
                "commission_usd": 0.35,
                "session": "OVERNIGHT",
                "exec_time_utc": (now + timedelta(seconds=1)).isoformat(),
            }
        ],
        positions=[{"symbol": "NVDA", "side": pos_side, "qty": pos_sign * 5}],
        now_utc=now + timedelta(seconds=1),
    )
    assert rec["enforceable_managed_covered_shares"] == 5
    assert rec["unprotected_shares_count"] == 0

    # 2. Inject a stale wrong-side armed record (same side as live position, NOT closing side).
    # _recompute_coverage_locked MUST refuse coverage (fail-closed) and trigger MUST refuse exit.
    sub._armed_protections_by_entry["NVDA"] = {
        "cid-stale-wrong-side": {
            "symbol": "NVDA",
            "entry_client_order_id": "cid-stale-wrong-side",
            "side": wrong_exit_side,
            "qty": 10,
            "stop_price": float(stop_price),
            "session": "OVERNIGHT",
            "synthetic_armed": True,
            "limit_collar_bps": 50.0,
        }
    }
    sub._sync_armed_protection_summary_locked("NVDA")
    sub._recompute_coverage_locked(now + timedelta(seconds=2))
    assert sub.enforceable_managed_covered_shares == 0
    assert sub.unprotected_shares_count == 5
    assert sub.is_ready(now_utc=now + timedelta(seconds=2)) is True

    submitted_before = len(transport.submitted)
    refused_wrong_side = sub.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=trigger_mark,
        session="OVERNIGHT",
        now_utc=now + timedelta(seconds=2),
        client_order_id=f"cid-p1g-wrong-side-exit-{pos_side.lower()}",
    )
    assert refused_wrong_side["admitted"] is False
    assert refused_wrong_side["triggered"] is False
    assert refused_wrong_side["status"] == "REFUSED"
    assert refused_wrong_side["reason"] == "SYNTHETIC_EXIT_SIDE_MISMATCH"
    assert len(transport.submitted) == submitted_before

    # 3. Even if matching-side armed records sum to 15 (> live 5 sh),
    # trigger_synthetic_protective_exit clamps to current_pos_qty == 5 (never flips to 10 sh).
    sub._armed_protections_by_entry["NVDA"] = {
        "cid-stale-a": {
            "symbol": "NVDA",
            "entry_client_order_id": "cid-stale-a",
            "side": required_exit_side,
            "qty": 10,
            "stop_price": float(stop_price),
            "session": "OVERNIGHT",
            "synthetic_armed": True,
            "limit_collar_bps": 50.0,
        },
        cid_live: {
            "symbol": "NVDA",
            "entry_client_order_id": cid_live,
            "side": required_exit_side,
            "qty": 5,
            "stop_price": float(stop_price),
            "session": "OVERNIGHT",
            "synthetic_armed": True,
            "limit_collar_bps": 50.0,
        },
    }
    sub._sync_armed_protection_summary_locked("NVDA")
    sub._recompute_coverage_locked(now + timedelta(seconds=3))
    assert sub.enforceable_managed_covered_shares == 5
    assert sub.unprotected_shares_count == 0

    clamped_exit = sub.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=trigger_mark,
        session="OVERNIGHT",
        now_utc=now + timedelta(seconds=3),
        client_order_id=f"cid-p1g-clamped-exit-{pos_side.lower()}",
    )
    assert clamped_exit["admitted"] is True
    assert clamped_exit["triggered"] is True
    assert clamped_exit["qty"] == 5
    assert clamped_exit["side"] == required_exit_side
    last_order, _last_contract, _last_acct, last_is_exit = transport.submitted[-1]
    assert last_is_exit is True
    assert int(last_order.quantity) == 5
    assert str(last_order.side).rsplit(".", 1)[-1] == broker_exit_side

    # 4. Flat reconcile with no tracked exit order (external flat close) retires stale records and
    # refuses synthetic exit while flat.
    rec_ext_flat = sub.reconcile_broker_state(
        open_orders=[],
        all_orders=[],
        executions=[],
        positions=[],
        now_utc=now + timedelta(seconds=4),
    )
    assert rec_ext_flat["unprotected_shares_count"] == 0
    assert "NVDA" not in sub._armed_protections
    assert "NVDA" not in sub._armed_protections_by_entry


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("deliver_exit_fill_event", [True, False])
def test_p1h_flat_retirement_preserves_working_unfilled_sibling_synthetic_protection(
    tmp_path: Path,
    side: rk.Side,
    deliver_exit_fill_event: bool,
) -> None:
    """P1-H: Flat retirement must keep a still-working, unfilled sibling entry's protection."""
    acct = _du_test_account("7788999")
    now = datetime(2026, 12, 8, 2, 0, tzinfo=UTC)  # Monday 21:00 ET (OVERNIGHT)
    variant = "e5r" if deliver_exit_fill_event else "e5n"
    run_dir = tmp_path / f"p1h_{side}_{variant}"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=run_dir,
        duckdb_path=run_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    assert sub.heartbeat_synthetic_supervisor(now_utc=now) is not None

    if side == "LONG":
        a_limit, a_stop, a_stop_lim = Decimal("100.00"), Decimal("97.00"), Decimal("96.50")
        b_limit, b_stop, b_stop_lim = Decimal("95.00"), Decimal("92.00"), Decimal("91.50")
        a_breach, b_breach = Decimal("96.00"), Decimal("91.00")
        exit_side: rk.Side = "SHORT"
        broker_exit_side = "SELL"
        pos_sign = 1
    else:
        a_limit, a_stop, a_stop_lim = Decimal("100.00"), Decimal("103.00"), Decimal("103.50")
        b_limit, b_stop, b_stop_lim = Decimal("105.00"), Decimal("108.00"), Decimal("108.50")
        a_breach, b_breach = Decimal("104.00"), Decimal("109.00")
        exit_side = "LONG"
        broker_exit_side = "BUY"
        pos_sign = -1

    # 1. Entry A (10 sh) fills & is armed with synthetic protection.
    cid_a = f"cid-p1h-{side.lower()}-{variant}-a"
    entry_a = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=10,
        limit_price=a_limit,
        stop_price=a_stop,
        stop_limit_price=a_stop_lim,
        session="OVERNIGHT",
        client_order_id=cid_a,
        now_utc=now,
    )
    assert entry_a["admitted"] is True
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_a
    ]
    sub.handle_order_event(
        {
            "client_order_id": cid_a,
            "status": "FILLED",
            "ts_utc": (now + timedelta(seconds=1)).isoformat(),
            "filled_qty": 10.0,
            "exec_id": f"EXEC-P1H-{side}-{variant}-A",
            "fill_price": float(a_limit),
            "cum_filled_qty": None,
        }
    )
    rec_a = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 10}],
        now_utc=now + timedelta(seconds=1),
    )
    assert rec_a["enforceable_managed_covered_shares"] == 10
    assert rec_a["unprotected_shares_count"] == 0

    # 2. Production lock refresh admits sibling Entry B (5 sh) while working/unfilled.
    lock.reconcile({})
    cid_b = f"cid-p1h-{side.lower()}-{variant}-b"
    entry_b = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=5,
        limit_price=b_limit,
        stop_price=b_stop,
        stop_limit_price=b_stop_lim,
        session="OVERNIGHT",
        client_order_id=cid_b,
        now_utc=now + timedelta(seconds=2),
    )
    assert entry_b["admitted"] is True
    assert any(str(o.get("client_order_id") or "") == cid_b for o in transport.open_orders)

    # 3. Entry A breaches stop -> clamped synthetic exit (10 sh, NOT 15) executes & stamps ONLY A.
    exit_a_cid = f"cid-p1h-{side.lower()}-{variant}-exit-a"
    exit_a = sub.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=a_breach,
        session="OVERNIGHT",
        now_utc=now + timedelta(seconds=3),
        client_order_id=exit_a_cid,
    )
    assert exit_a["admitted"] is True
    assert exit_a["triggered"] is True
    assert exit_a["qty"] == 10
    assert exit_a["side"] == exit_side
    last_order_a, _c_a, _a_a, is_exit_a = transport.submitted[-1]
    assert is_exit_a is True
    assert int(last_order_a.quantity) == 10
    assert str(last_order_a.side).rsplit(".", 1)[-1] == broker_exit_side
    assert sub._armed_protections_by_entry["NVDA"][cid_a].get("last_exit_client_order_id") == (
        exit_a_cid
    )
    assert "last_exit_client_order_id" not in sub._armed_protections_by_entry["NVDA"][cid_b]

    # 4. Broker fills Exit A -> position goes flat while Entry B remains working & unfilled.
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != exit_a_cid
    ]
    if deliver_exit_fill_event:
        sub.handle_order_event(
            {
                "client_order_id": exit_a_cid,
                "status": "FILLED",
                "ts_utc": (now + timedelta(seconds=4)).isoformat(),
                "filled_qty": 10.0,
                "exec_id": f"EXEC-P1H-{side}-{variant}-EXITA",
                "fill_price": float(a_breach),
                "cum_filled_qty": None,
            }
        )
        assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}
    else:
        assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_a, cid_b}

    rec_flat = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[],
        now_utc=now + timedelta(seconds=4),
    )
    assert rec_flat["unprotected_shares_count"] == 0
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}
    assert "last_exit_client_order_id" not in sub._armed_protections_by_entry["NVDA"][cid_b]
    assert sub._armed_protections["NVDA"]["qty"] == 5
    assert sub._armed_protections["NVDA"]["synthetic_qty"] == 5

    # 5. Entry B subsequently fills (5 sh) -> MUST stay fully protected (unprot=0, managed=5).
    t_b_fill = now + timedelta(seconds=5)
    assert sub.heartbeat_synthetic_supervisor(now_utc=t_b_fill) is not None
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_b
    ]
    sub.handle_order_event(
        {
            "client_order_id": cid_b,
            "status": "FILLED",
            "ts_utc": t_b_fill.isoformat(),
            "filled_qty": 5.0,
            "exec_id": f"EXEC-P1H-{side}-{variant}-B",
            "fill_price": float(b_limit),
            "cum_filled_qty": None,
        }
    )
    rec_b = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 5}],
        now_utc=t_b_fill,
    )
    assert rec_b["unprotected_shares_count"] == 0
    assert rec_b["enforceable_managed_covered_shares"] == 5
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}
    assert sub.is_ready(now_utc=t_b_fill) is True
    assert sub.block_reason(now_utc=t_b_fill) is None

    # 6. Entry B's stop breach executes cleanly (never REFUSED / NO_ARMED_SYNTHETIC_PROTECTION).
    exit_b_cid = f"cid-p1h-{side.lower()}-{variant}-exit-b"
    exit_b = sub.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=b_breach,
        session="OVERNIGHT",
        now_utc=now + timedelta(seconds=6),
        client_order_id=exit_b_cid,
    )
    assert exit_b["admitted"] is True
    assert exit_b["triggered"] is True
    assert exit_b["status"] == "ACCEPTED"
    assert exit_b.get("reason") != "NO_ARMED_SYNTHETIC_PROTECTION"
    assert exit_b["qty"] == 5
    assert exit_b["side"] == exit_side
    last_order_b, _c_b, _a_b, is_exit_b = transport.submitted[-1]
    assert is_exit_b is True
    assert int(last_order_b.quantity) == 5
    assert str(last_order_b.side).rsplit(".", 1)[-1] == broker_exit_side


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_p1h_flat_retirement_preserves_working_unfilled_sibling_native_rth_owner_tracking(
    tmp_path: Path,
    side: rk.Side,
) -> None:
    """P1-H/NB-3: Native RTH working sibling retains per-entry owner tracking across flat close."""
    acct = _du_test_account("7789000")
    now = datetime(2026, 12, 7, 15, 30, tzinfo=UTC)  # Monday 10:30 ET (RTH)
    run_dir = tmp_path / f"p1h_rth_{side}"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=run_dir,
        duckdb_path=run_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
    )
    if side == "LONG":
        a_limit, a_stop, a_stop_lim = Decimal("100.00"), Decimal("97.00"), Decimal("96.50")
        b_limit, b_stop, b_stop_lim = Decimal("95.00"), Decimal("92.00"), Decimal("91.50")
        pos_sign = 1
    else:
        a_limit, a_stop, a_stop_lim = Decimal("100.00"), Decimal("103.00"), Decimal("103.50")
        b_limit, b_stop, b_stop_lim = Decimal("105.00"), Decimal("108.00"), Decimal("108.50")
        pos_sign = -1

    cid_a = f"cid-p1h-rth-{side.lower()}-a"
    entry_a = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=10,
        limit_price=a_limit,
        stop_price=a_stop,
        stop_limit_price=a_stop_lim,
        session="RTH",
        client_order_id=cid_a,
        now_utc=now,
    )
    assert entry_a["admitted"] is True
    stop_a_cid = str(sub._armed_protections_by_entry["NVDA"][cid_a]["client_order_id"])
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_a
    ]
    sub.handle_order_event(
        {
            "client_order_id": cid_a,
            "status": "FILLED",
            "ts_utc": (now + timedelta(seconds=1)).isoformat(),
            "filled_qty": 10.0,
            "exec_id": f"EXEC-P1H-RTH-{side}-A",
            "fill_price": float(a_limit),
            "cum_filled_qty": None,
        }
    )
    sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 10}],
        now_utc=now + timedelta(seconds=1),
    )

    lock.reconcile({})
    cid_b = f"cid-p1h-rth-{side.lower()}-b"
    entry_b = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=5,
        limit_price=b_limit,
        stop_price=b_stop,
        stop_limit_price=b_stop_lim,
        session="RTH",
        client_order_id=cid_b,
        now_utc=now + timedelta(seconds=2),
    )
    assert entry_b["admitted"] is True

    # Entry A's native stop fills -> broker flat while Entry B and its stop remain resting.
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != stop_a_cid
    ]
    sub.handle_order_event(
        {
            "client_order_id": stop_a_cid,
            "status": "FILLED",
            "ts_utc": (now + timedelta(seconds=3)).isoformat(),
            "filled_qty": 10.0,
            "exec_id": f"EXEC-P1H-RTH-{side}-STOPA",
            "fill_price": float(a_stop),
            "cum_filled_qty": None,
        }
    )
    rec_flat = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[],
        now_utc=now + timedelta(seconds=3),
    )
    assert rec_flat["unprotected_shares_count"] == 0
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}

    # Entry B fills -> native covered and still owner-tracked in _armed_protections_by_entry.
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_b
    ]
    sub.handle_order_event(
        {
            "client_order_id": cid_b,
            "status": "FILLED",
            "ts_utc": (now + timedelta(seconds=4)).isoformat(),
            "filled_qty": 5.0,
            "exec_id": f"EXEC-P1H-RTH-{side}-B",
            "fill_price": float(b_limit),
            "cum_filled_qty": None,
        }
    )
    rec_b = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 5}],
        now_utc=now + timedelta(seconds=4),
    )
    assert rec_b["native_covered_shares"] == 5
    assert rec_b["unprotected_shares_count"] == 0
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("deliver_exit_fill_event", [True, False])
@pytest.mark.parametrize("fill_delivery_mode", ["both", "event", "row"])
def test_p1i_flat_retirement_preserves_partially_filled_working_sibling_leaves(
    tmp_path: Path,
    side: rk.Side,
    deliver_exit_fill_event: bool,
    fill_delivery_mode: str,
) -> None:
    """P1-I: Flat retirement preserves remaining leaves protection for partially filled sibling."""
    acct = _du_test_account("7789001")
    now = datetime(2026, 12, 8, 2, 0, tzinfo=UTC)  # Monday 21:00 ET (OVERNIGHT)
    variant = f"{'pfe' if deliver_exit_fill_event else 'pfn'}_{fill_delivery_mode}"
    run_dir = tmp_path / f"p1i_{side}_{variant}"
    lock = CrossLaneSymbolLock()
    transport = _StubIbkrTransport()
    sub = IbkrNativePaperSubmitter(
        manifest_dir=run_dir,
        duckdb_path=run_dir / "paper_lane_ibkr.duckdb",
        account_id=acct,
        transport=transport,
        rate_budget=rk.ProtectiveExitRateBudget(3000, rk.MIN_EXIT_RATE_RESERVE_FRACTION),
        breaker=rk.DailyDrawdownBreaker(Decimal("200000"), Decimal("0.015")),
        symbol_lock=lock,
        overnight_permission_verified=True,
        synthetic_supervisor_armed=True,
    )
    assert sub.heartbeat_synthetic_supervisor(now_utc=now) is not None

    if side == "LONG":
        a_limit, a_stop, a_stop_lim = Decimal("100.00"), Decimal("97.00"), Decimal("96.50")
        b_limit, b_stop, b_stop_lim = Decimal("95.00"), Decimal("92.00"), Decimal("91.50")
        a_breach, b_breach = Decimal("95.00"), Decimal("91.00")
        exit_side: rk.Side = "SHORT"
        broker_exit_side = "SELL"
        pos_sign = 1
    else:
        a_limit, a_stop, a_stop_lim = Decimal("100.00"), Decimal("103.00"), Decimal("103.50")
        b_limit, b_stop, b_stop_lim = Decimal("105.00"), Decimal("108.00"), Decimal("108.50")
        a_breach, b_breach = Decimal("105.00"), Decimal("109.00")
        exit_side = "LONG"
        broker_exit_side = "BUY"
        pos_sign = -1

    # 1. Entry A (10 sh) fills -> position 10.
    cid_a = f"cid-p1i-{side.lower()}-{variant}-a"
    entry_a = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=10,
        limit_price=a_limit,
        stop_price=a_stop,
        stop_limit_price=a_stop_lim,
        session="OVERNIGHT",
        client_order_id=cid_a,
        now_utc=now,
    )
    assert entry_a["admitted"] is True
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_a
    ]
    sub.handle_order_event(
        {
            "client_order_id": cid_a,
            "status": "FILLED",
            "ts_utc": (now + timedelta(seconds=1)).isoformat(),
            "filled_qty": 10.0,
            "exec_id": f"EXEC-P1I-{side}-{variant}-A",
            "fill_price": float(a_limit),
            "cum_filled_qty": None,
        }
    )
    rec_a = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 10}],
        now_utc=now + timedelta(seconds=1),
    )
    assert rec_a["unprotected_shares_count"] == 0
    assert rec_a["enforceable_managed_covered_shares"] == 10

    # 2. Sibling Entry B (5 sh) admitted, then partially fills 2/5 (3 leaves) & stays working.
    lock.reconcile({})
    cid_b = f"cid-p1i-{side.lower()}-{variant}-b"
    entry_b = sub.submit_entry(
        symbol="NVDA",
        side=side,
        qty=5,
        limit_price=b_limit,
        stop_price=b_stop,
        stop_limit_price=b_stop_lim,
        session="OVERNIGHT",
        client_order_id=cid_b,
        now_utc=now + timedelta(seconds=2),
    )
    assert entry_b["admitted"] is True
    if fill_delivery_mode in ("both", "event"):
        sub.handle_order_event(
            {
                "client_order_id": cid_b,
                "status": "PARTIALLY_FILLED",
                "ts_utc": (now + timedelta(seconds=2)).isoformat(),
                "filled_qty": 2.0,
                "exec_id": f"EXEC-P1I-{side}-{variant}-B1",
                "fill_price": float(b_limit),
                "cum_filled_qty": None,
            }
        )
    if fill_delivery_mode in ("both", "row"):
        for o in transport.open_orders:
            if str(o.get("client_order_id") or "") == cid_b:
                o["status"] = "PARTIALLY_FILLED"
                o["filled_qty"] = 2
                o["leaves_qty"] = 3
    rec_pre = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 12}],
        now_utc=now + timedelta(seconds=2),
    )
    assert rec_pre["unprotected_shares_count"] == 0

    # 3. Breach exit flattens all 12 shares (A: 10 + B partial: 2) while B keeps 3 working leaves.
    t_exit = now + timedelta(seconds=3)
    assert sub.heartbeat_synthetic_supervisor(now_utc=t_exit) is not None
    exit_a_cid = f"cid-p1i-{side.lower()}-{variant}-exit-a"
    exit_a = sub.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=a_breach,
        session="OVERNIGHT",
        now_utc=t_exit,
        client_order_id=exit_a_cid,
    )
    assert exit_a["admitted"] is True
    assert exit_a["triggered"] is True
    assert exit_a["qty"] == 12
    assert exit_a["side"] == exit_side
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != exit_a_cid
    ]
    if deliver_exit_fill_event:
        sub.handle_order_event(
            {
                "client_order_id": exit_a_cid,
                "status": "FILLED",
                "ts_utc": (now + timedelta(seconds=4)).isoformat(),
                "filled_qty": 12.0,
                "exec_id": f"EXEC-P1I-{side}-{variant}-EXITA",
                "fill_price": float(a_breach),
                "cum_filled_qty": None,
            }
        )

    rec_flat = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[],
        now_utc=now + timedelta(seconds=4),
    )
    assert rec_flat["unprotected_shares_count"] == 0
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}
    assert sub._armed_protections_by_entry["NVDA"][cid_b]["qty"] == 3
    assert sub._armed_protections["NVDA"]["qty"] == 3
    assert sub._armed_protections["NVDA"]["synthetic_qty"] == 3

    # 4. B fills remaining 3 shares -> position 3 MUST stay protected (unprot=0, managed=3).
    t_b2 = now + timedelta(seconds=5)
    assert sub.heartbeat_synthetic_supervisor(now_utc=t_b2) is not None
    transport.open_orders = [
        o for o in transport.open_orders if str(o.get("client_order_id") or "") != cid_b
    ]
    sub.handle_order_event(
        {
            "client_order_id": cid_b,
            "status": "FILLED",
            "ts_utc": t_b2.isoformat(),
            "filled_qty": 5.0,
            "exec_id": f"EXEC-P1I-{side}-{variant}-B2",
            "fill_price": float(b_limit),
            "cum_filled_qty": None,
        }
    )
    rec_b2 = sub.reconcile_broker_state(
        open_orders=transport.fetch_open_orders(),
        all_orders=[],
        executions=[],
        positions=[{"symbol": "NVDA", "side": side, "qty": pos_sign * 3}],
        now_utc=t_b2,
    )
    assert rec_b2["unprotected_shares_count"] == 0
    assert rec_b2["enforceable_managed_covered_shares"] == 3
    assert set(sub._armed_protections_by_entry["NVDA"].keys()) == {cid_b}
    assert sub.is_ready(now_utc=t_b2) is True
    assert sub.block_reason(now_utc=t_b2) is None

    # 5. B's stop breach exit is admitted for the remaining 3 shares.
    exit_b_cid = f"cid-p1i-{side.lower()}-{variant}-exit-b"
    exit_b = sub.trigger_synthetic_protective_exit(
        symbol="NVDA",
        mark_price=b_breach,
        session="OVERNIGHT",
        now_utc=now + timedelta(seconds=6),
        client_order_id=exit_b_cid,
    )
    assert exit_b["admitted"] is True
    assert exit_b["triggered"] is True
    assert exit_b["status"] == "ACCEPTED"
    assert exit_b.get("reason") != "NO_ARMED_SYNTHETIC_PROTECTION"
    assert exit_b["qty"] == 3
    assert exit_b["side"] == exit_side
    last_order_b, _c_b, _a_b, is_exit_b = transport.submitted[-1]
    assert is_exit_b is True
    assert int(last_order_b.quantity) == 3
    assert str(last_order_b.side).rsplit(".", 1)[-1] == broker_exit_side


def _check_paper_cache_outage(
    tmp_path: Path, outage: int | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tr = _StubIbkrTransport()
    adapter = IbkrPaperAdapter(tmp_path)
    sub = adapter.attach_native_submitter(account_id=_du_test_account(), transport=tr)
    assert _paper_read_entry(sub)["admitted"]
    tr.positions = [{"symbol": "SYNTH", "qty": 10}]
    tr.open_orders = tr.open_orders[1:]
    broker_orders = list(tr.open_orders)
    started, resume = threading.Event(), threading.Event()

    def blocked_orders() -> list[dict[str, Any]]:
        started.set()
        assert resume.wait(3)
        return list(tr.open_orders)

    with ThreadPoolExecutor(max_workers=1) as pool:
        initial = datetime.now(UTC) - timedelta(seconds=outage if isinstance(outage, int) else 0)
        tr.broker_response_utc = initial
        with monkeypatch.context() as clock:
            stamp = Mock(wraps=datetime)
            stamp.now.return_value = initial
            clock.setattr("tier0_sota.live.ibkr_submitter.datetime", stamp)
            first = adapter.schedule_broker_read(pool)
            assert first is not None
            first.result(timeout=5)
        assert adapter.broker_read_status(now_utc=initial)["native_covered_shares"] == 10
        during = None
        if outage == "during_read":
            monkeypatch.setattr(tr, "fetch_open_orders", blocked_orders)
            sub.read_requested.set()
            pending = adapter.schedule_broker_read(pool)
            assert pending is not None and started.wait(3)
        else:
            assert isinstance(outage, int)
            during = adapter.broker_read_status(now_utc=initial + timedelta(seconds=outage))
        # ibapi reconnects transparently. Only the account summary is refreshed.
        broker_orders.clear()
        tr.broker_response_utc = datetime.now(UTC)
        if outage == "during_read":
            resume.set()
        else:
            sub.read_requested.set()
            pending = adapter.schedule_broker_read(pool)
        assert pending is not None
        pending.result(timeout=5)
        after = adapter.write_status()["ibkr_paper"]
        assert not broker_orders and len(tr.open_orders) == 1
        assert after["result"] == "CACHE_COVERED"
        assert after["last_account_response_utc"] == tr.broker_response_utc.isoformat()
        assert "last_broker_response_utc" not in after and "last_good_read_utc" not in after
        if during is not None:
            assert during["result"] == ("NOT_READ" if outage == 181 else "CACHE_COVERED")
        for snapshot in (after, during):
            if snapshot is not None:
                assert snapshot["broker_verified"] is False
                assert snapshot["broker_verified_at_utc"] is None
                assert snapshot["counts_source"] == "NAUTILUS_CACHE"


def _check_paper_cache_boundary(tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    tr = _StubIbkrTransport()
    adapter = IbkrPaperAdapter(tmp_path)
    sub = adapter.attach_native_submitter(account_id=_du_test_account(), transport=tr)
    if case in ("other_account", "fraction"):
        tr.positions = [{"symbol": "SYNTH", "qty": 1.5 if case == "fraction" else 10}]
        if case == "other_account":
            tr.positions[0]["account_id"] = _du_test_account("8383838")
    elif case == "entry":
        now = datetime(2026, 12, 21, 15, 30, tzinfo=UTC)
        tr.broker_response_utc = now
        stamp = Mock(wraps=datetime)
        stamp.now.return_value = now
        monkeypatch.setattr("tier0_sota.live.ibkr_submitter.datetime", stamp)
    else:
        assert _paper_read_entry(sub)["admitted"]
        tr.open_orders = tr.open_orders[1:]
        tr.positions = [{"symbol": "SYNTH", "qty": 10}]
        if case == "same_side":
            tr.open_orders.append(
                dict(tr.open_orders[0], client_order_id="foreign", side="BUY", leaves_qty=6)
            )
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = adapter.schedule_broker_read(pool)
        assert pending is not None
        pending.result(timeout=5)
    doc = adapter.write_status()
    snapshot = doc["ibkr_paper"]
    if case in ("other_account", "fraction"):
        assert snapshot["result"] == "NOT_READ"
        assert snapshot["positions"] is None
        assert snapshot["last_read_fault"] == "IBKR_READ_FAILED:ValueError"
    elif case == "entry":
        assert tr.broker_response_utc is not None
        now = tr.broker_response_utc
        assert adapter.broker_read_status(now_utc=now)["positions"] == {}
        entry = _paper_read_entry(sub, now=now)
        assert entry["admitted"] and "IBKR_BROKER_STATE_UNAVAILABLE" in entry["tags"]
        assert "IBKR_BROKER_STATE_UNAVAILABLE" in tr.submitted[0][0].tags
        assert sub.counters["ibkr_broker_state_unavailable_total"] == 1
    elif case == "same_side":
        assert snapshot["over_stacked_stop_shares"] == 0
        assert snapshot["coverage_by_symbol"]["SYNTH"]["same_side_stop_shares"] == 6
        assert snapshot["result"] == "CACHE_COVERED"
        # A sell stop left from the prior long would now increase a short.
        tr.positions[0]["qty"] = -10
        tr.open_orders = tr.open_orders[:1]
        sub.read_requested.set()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = adapter.schedule_broker_read(pool)
            assert pending is not None
            pending.result(timeout=5)
        short = adapter.broker_read_status()
        assert short["coverage_by_symbol"]["SYNTH"]["same_side_stop_shares"] == 10
        assert short["result"] == "CACHE_UNPROTECTED"
        assert short["native_covered_shares"] == short["over_stacked_stop_shares"] == 0
    else:
        assert doc["native_covered_shares"] == doc["enforceable_managed_covered_shares"] == 0
        assert doc["first_broker_exercise_qualified"] is False
        assert snapshot["result"] == "CACHE_COVERED"
        assert snapshot["native_covered_shares"] == 10
        observed = IbkrPaperAdapter(tmp_path).write_status(observation=True)
        assert observed["native_covered_shares"] == 0
        assert observed["ibkr_paper"] == snapshot
        for published in (doc, observed):
            assert published["last_read_fault"] == "IBKR_BROKER_STATE_UNAVAILABLE"
            assert published["unprotected_shares_count_at_utc"] is None
