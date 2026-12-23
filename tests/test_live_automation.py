"""Unit & integration tests for tier0_sota.live (mocked broker/network calls)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from uuid import uuid4

import duckdb
import polars as pl
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderClass
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE
from tests.tv_pack_fixtures import complete_pack, scan_json

from tier0_sota import engine
from tier0_sota.live import (
    ALPACA_LANE_PROFILES,
    DEFAULT_PIN_SYMBOLS,
    PAPER_ALPACA_ENDPOINT,
    AlpacaPaperLane,
    CrossLaneSymbolLock,
    ExtremeMoverScanner,
    IbkrPaperAdapter,
    PaperFarmCoordinator,
    aggregate_finra_trf_ratios,
    aggregate_paper_farm_performance,
    execution,
    performance,
    select_short_or_inverse_fallback,
)
from tier0_sota.live import paper_farm as pf
from tier0_sota.live.execution import Guard
from tier0_sota.live.paper_farm import (
    IBKR_PAPER_MAX_RPM,
    borrow_accrual_days,
    classify_symbol_liquidity_quality,
    compute_short_borrow_accrual,
    compute_tca_record,
    evaluate_mtf_decisive_entry,
    is_causal_neutral_admission,
    join_fills_with_quotes_asof,
    load_adverse_selection_tca_map,
    resolve_dynamic_confidence_sizing,
    resolve_mtf_sync_context,
    round_lot_up,
    select_situation_lane,
)
from tier0_sota.live.performance import _read_duckdb_counts, record_paper_farm_telemetry
from tier0_sota.live.runner import (
    _resolve_pin_symbols,
    exit_context,
    reconcile_fills,
)
from tier0_sota.live.runner import (
    build_live_lane_preset_bundle as runner_build_bundle,
)
from tier0_sota.live.scanner import (
    INVERSE_ETF_ANNUAL_EXPENSE_RATES,
    OVERNIGHT_SEED_SYMBOLS,
    build_live_lane_preset_bundle,
)
from tier0_sota.risk import MAX_STOP_LOSS_PCT
from tier0_sota.tv.bridge import PresetOrigin

# Legitimate pre-cutover OVERNIGHT BOATS instant: Thu 2026-12-03 22:00 ET.
_PRE_CUTOVER_OVERNIGHT_BOATS_UTC = datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC)


def _utc_ns(moment: datetime) -> int:
    utc = moment.astimezone(UTC)
    return (
        int((utc - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()) * 1_000_000_000
        + utc.microsecond * 1_000
    )


class _AnchoredDateTimeMeta(type):
    def __instancecheck__(cls, obj: object) -> bool:
        return isinstance(obj, datetime)


def _anchor_execution_clock(monkeypatch: pytest.MonkeyPatch, fixed_now: datetime) -> None:
    """Anchor ``execution`` wall-clock reads to ``fixed_now`` without stubbing feed selection."""
    utc_now = fixed_now.astimezone(UTC)
    fixed_ns = _utc_ns(utc_now)
    fixed_s = utc_now.timestamp()

    class _AnchoredDateTime(datetime, metaclass=_AnchoredDateTimeMeta):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return utc_now.astimezone(tz) if tz is not None else utc_now.replace(tzinfo=None)

    clock = SimpleNamespace(
        time_ns=lambda: fixed_ns,
        time=lambda: fixed_s,
        monotonic=time.monotonic,
        sleep=time.sleep,
    )
    monkeypatch.setattr(execution, "time", clock)
    monkeypatch.setattr(execution, "datetime", _AnchoredDateTime)


def _make_bar(open_px: float, close_px: float, vol: float) -> SimpleNamespace:
    return SimpleNamespace(
        timestamp=datetime(2026, 10, 15, 14, 59, tzinfo=UTC),
        open=open_px,
        high=max(open_px, close_px),
        low=min(open_px, close_px),
        close=close_px,
        volume=vol,
    )


class _FakeScreener:
    def get_most_actives(self, _req: object) -> SimpleNamespace:
        return SimpleNamespace(
            most_actives=[
                SimpleNamespace(symbol="AAPL", price=225.0, volume=80_000_000, percent_change=0.4),
                SimpleNamespace(symbol="SOXL", price=32.0, volume=40_000_000, percent_change=8.5),
            ]
        )

    def get_market_movers(self, _req: object) -> SimpleNamespace:
        return SimpleNamespace(
            gainers=[
                SimpleNamespace(symbol="SMCI", price=42.0, volume=25_000_000, percent_change=11.2)
            ],
            losers=[
                SimpleNamespace(symbol="SOXS", price=24.0, volume=30_000_000, percent_change=-8.4)
            ],
        )


def _dated_snapshots(req: Any, day: str, closes: dict[str, float]) -> dict[str, SimpleNamespace]:
    return {
        sym: SimpleNamespace(previous_daily_bar=SimpleNamespace(timestamp=day, close=closes[sym]))
        for sym in req.symbol_or_symbols
        if sym in closes
    }


class _FakeDataClient:
    def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
        return _dated_snapshots(
            req, "2026-10-14", {"AAPL": 225, "SOXL": 29.5, "SMCI": 37.8, "SOXS": 26.2}
        )

    def get_stock_bars(self, _req: object) -> SimpleNamespace:
        base = [_make_bar(10.0, 10.0, 100.0) for _ in range(10)]
        return SimpleNamespace(
            data={
                "SPY": [_make_bar(500.0, 502.0, 1000.0), _make_bar(502.0, 503.0, 1000.0)],
                "AAPL": [*base, _make_bar(225.0, 225.5, 110.0)],
                "SOXL": [*base, _make_bar(29.5, 32.0, 600.0)],
                "SMCI": [*base, _make_bar(37.8, 42.0, 500.0)],
                "SOXS": [*base, _make_bar(26.2, 24.0, 450.0)],
            }
        )

    def get_stock_trades(self, _req: object) -> SimpleNamespace:
        return SimpleNamespace(
            data={
                "SOXL": [
                    SimpleNamespace(symbol="SOXL", size=400, exchange="D"),
                    SimpleNamespace(symbol="SOXL", size=600, exchange="Q"),
                ],
                "SMCI": [SimpleNamespace(symbol="SMCI", size=300, exchange="D")],
            }
        )


class _FakeTradingClient:
    def __init__(self, *, shortable: bool = True, etb: bool = True) -> None:
        self.shortable = shortable
        self.etb = etb
        self.orders: list[object] = []
        self.confirmed: dict[str, SimpleNamespace] = {}

    def get_order_by_id(self, order_id: str) -> SimpleNamespace:
        return self.confirmed.get(order_id, SimpleNamespace(filled_qty="0", status="accepted"))

    def get_open_position(self, symbol: str) -> SimpleNamespace:
        return next(row for row in self.confirmed.values() if row.symbol == symbol)

    def get_asset(self, symbol: str) -> SimpleNamespace:
        return SimpleNamespace(symbol=symbol, shortable=self.shortable, easy_to_borrow=self.etb)

    def get_all_assets(self, _req: object) -> list[SimpleNamespace]:
        return [self.get_asset("SOXL"), self.get_asset("SOXS"), self.get_asset("SMCI")]

    def submit_order(self, req: object) -> SimpleNamespace:
        oid = f"ord-{len(self.orders) + 1}"
        self.orders.append(req)
        return SimpleNamespace(id=oid, status="accepted")


def test_scanner_filters_flat_megacaps_and_enriches_trf_and_borrow(tmp_path: Path) -> None:
    assert DEFAULT_PIN_SYMBOLS == ("SOXL", "SOXS", "TQQQ", "SQQQ")
    scanner = ExtremeMoverScanner(
        screener_client=_FakeScreener(),
        data_client=_FakeDataClient(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
    )
    out = tmp_path / "movers.json"
    doc = scanner.scan(top_k=10, output_path=out, now_utc=datetime(2026, 10, 15, 15, 0, tzinfo=UTC))
    syms = [e["symbol"] for e in doc["entries"]]
    assert "AAPL" not in syms
    assert "SOXL" in syms
    assert "SMCI" in syms
    assert "SOXS" in syms
    soxl = next(e for e in doc["entries"] if e["symbol"] == "SOXL")
    assert soxl["darkpool_trf_ratio"] == 0.4
    assert soxl["borrow_source"] == "alpaca_paper_asset"
    assert soxl["shortable"] is True
    assert out.is_file()


def test_finra_trf_ratio_aggregation() -> None:
    agg = aggregate_finra_trf_ratios(
        [
            SimpleNamespace(symbol="NVDA", size=250, exchange="D"),
            SimpleNamespace(symbol="NVDA", size=750, exchange="V"),
        ]
    )
    assert agg["NVDA"]["darkpool_trf_ratio"] == 0.25


def test_live_activity_replay_and_split_borrow_accrual(tmp_path: Path) -> None:
    class ReplayClient(_FakeTradingClient):
        def get(self, path: str, params: dict[str, str]) -> list[dict[str, str]]:
            assert path == "/account/activities/FILL"
            return [
                {
                    "id": f"execution-{i}",
                    "order_id": "ord-1",
                    "qty": "30",
                    "cum_qty": str(i * 30),
                    "side": "buy",
                    "symbol": "SOXS",
                    "transaction_time": "2026-11-20T15:00:00Z",
                    "price": "25.02",
                }
                for i in (1, 2)
            ]

    client = ReplayClient()
    lane = AlpacaPaperLane("ALPACA_PA2", tmp_path, client, CrossLaneSymbolLock())
    submitted = lane.submit_guarded_entry(
        symbol="SOXS",
        side="LONG",
        ref_price=Decimal("25.00"),
        arrival_price=Decimal("25.01"),
        origin="INVERSE_HEDGE_SOXS",
        annual_borrow_rate=Decimal("0.12"),
        prior_close=Decimal("24"),
        client_order_id="scan-1",
    )
    assert submitted
    client.confirmed["ord-1"] = SimpleNamespace(
        client_order_id="scan-1", side=SimpleNamespace(value="buy")
    )
    assert reconcile_fills(lane) == 2
    # A restart can replay a committed page before its cursor has been checkpointed.
    with duckdb.connect(str(lane.duckdb_path)) as conn:
        conn.execute("DELETE FROM paper_activity_cursor")
    assert reconcile_fills(lane) == 0
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as conn:
        assert conn.execute(
            "SELECT count(*),sum(filled_qty),sum(borrow_fee_usd),"
            "avg(implementation_shortfall_bps) FROM paper_tca_fills"
        ).fetchone() == (2, Decimal("60"), Decimal("2.4"), 8.0)


def test_worker_admits_one_paper_oto_from_fresh_sip_trades(tmp_path: Path, monkeypatch) -> None:
    stop = threading.Event()

    class Broker(_FakeTradingClient):
        def __init__(self):
            super().__init__()
            self.identity = uuid4()

        def get_account(self):
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self):
            return []

        def get_orders(self, request):
            return []

        def get_clock(self):
            return SimpleNamespace(is_open=True)

        def get_asset(self, symbol):
            return SimpleNamespace(tradable=True, attributes=[])

        def get_order_by_id(self, order_id, *args):
            request = self.orders[0]
            assert isinstance(request, LimitOrderRequest) and request.stop_loss is not None
            child = SimpleNamespace(
                id="child",
                status=SimpleNamespace(value="held"),
                replaced_by=None,
                symbol=request.symbol,
                side=SimpleNamespace(value="sell"),
                stop_price=str(request.stop_loss.stop_price),
            )
            return SimpleNamespace(
                id=order_id,
                legs=[child],
                status=SimpleNamespace(value="new"),
                filled_qty="0",
                filled_avg_price=None,
            )

    brokers = {acct: Broker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)

    class Quotes:
        def get_stock_latest_quote(self, request):
            return {
                "NVDA": SimpleNamespace(
                    bid_price=100, ask_price=100.01, timestamp=datetime.now(UTC)
                )
            }

    class Stream:
        def __init__(self, *args, feed):
            self.feed = feed
            self.subscribed = threading.Event()

        def subscribe_trades(self, callback, *symbols):
            self.callback = callback
            if "NVDA" in symbols:
                self.subscribed.set()

        def run(self):
            assert self.subscribed.wait(15)
            if self.feed.value == "sip":
                for _ in range(2):
                    asyncio.run(
                        self.callback(
                            SimpleNamespace(symbol="NVDA", price=100, timestamp=datetime.now(UTC))
                        )
                    )
                stop.set()
            assert stop.wait(15)

        def stop(self):
            stop.set()

    now = datetime.now(UTC).isoformat()
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "NVDA",
                        **MOVER_ADMISSION_EVIDENCE,
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "RTH",
                        "bar_close_utc": now,
                        "natr_pct": 0.012,
                        "last_price": 100,
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", Stream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=Quotes())
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _: "RTH")
    execution.run_execution(tmp_path, stop=stop)
    submitted = [o for broker in brokers.values() for o in broker.orders]
    assert len(submitted) == 1
    entry = submitted[0]
    assert isinstance(entry, LimitOrderRequest) and entry.order_class == OrderClass.OTO
    assert entry.stop_loss is not None and entry.limit_price is not None
    assert entry.stop_loss.stop_price < entry.limit_price
    with duckdb.connect(str(farm.lanes["ALPACA_PA3"].duckdb_path)) as db:
        assert db.execute("SELECT count(*) FROM paper_entry_decisions").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM paper_tca_fills").fetchone() == (0,)


def test_adverse_published_farm_calibration_holds_new_risk(tmp_path: Path) -> None:
    receipt = {
        "schema_version": "tier0.tca-calibration-manifest.v1",
        "paper_only": True,
        "live_execution_enabled": False,
        "duckdb_errors": [],
        "parity_within_2x_envelope": False,
    }
    path = tmp_path / "tca_calibration_manifest.json"
    path.write_text(json.dumps(receipt))
    assert not execution.cost_calibration_allows_entry(tmp_path)
    path.write_text(json.dumps(receipt | {"parity_within_2x_envelope": True}))
    assert execution.cost_calibration_allows_entry(tmp_path)


def test_execution_worker_ratchets_confirmed_oto_and_restores_stop(tmp_path: Path) -> None:
    class Broker(_FakeTradingClient):
        def replace_order_by_id(self, oid, request):
            assert oid == "protective"
            child.stop_price = str(request.stop_price)
            return child

    broker = Broker()
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, broker, CrossLaneSymbolLock())
    order = lane.submit_guarded_entry(
        symbol="SPY", side="LONG", ref_price=Decimal("100"), client_order_id="parent"
    )
    assert order
    initial = Decimal(str(order["stop_price"]))
    child = SimpleNamespace(
        id="protective",
        symbol="SPY",
        side="sell",
        type="stop",
        qty="1",
        filled_qty="0",
        stop_price=str(initial),
        status=SimpleNamespace(value="new"),
    )
    broker.confirmed[child.id] = child
    parent = SimpleNamespace(
        status=SimpleNamespace(value="filled"), filled_qty="1", filled_avg_price="100"
    )
    guard = Guard(
        lane,
        "parent",
        "SPY",
        "LONG",
        initial,
        initial,
        Decimal("0.015"),
        "RTH",
        False,
        parent,
        child,
    )
    for price in ("101", "103", "105", "110"):
        previous = guard.stop
        guard.on_price(Decimal(price), "RTH")
        assert guard.stop >= previous
    assert guard.stop > Decimal("100")
    guard.on_price(guard.stop, "RTH")
    assert not guard.triggered and len(broker.orders) == 1
    with duckdb.connect(str(lane.duckdb_path)) as db:
        assert db.execute("SELECT active_stop FROM paper_entry_decisions").fetchone() == (
            guard.stop,
        )


def test_replaced_child_exit_uses_owned_stop_and_causal_arrival(tmp_path: Path) -> None:
    submitted = datetime(2026, 11, 25, 15, 0, tzinfo=UTC)
    side = SimpleNamespace(value="sell")
    child = SimpleNamespace(
        id="new",
        replaces="old",
        symbol="NVDA",
        stop_price="101",
        client_order_id="new-leg",
        submitted_at=submitted,
        side=side,
    )
    original = SimpleNamespace(id="old", replaces=None)
    parent = SimpleNamespace(id="parent-id", side=SimpleNamespace(value="buy"), legs=[original])

    class Broker(_FakeTradingClient):
        def get_order_by_client_id(self, cid):
            assert cid == "signal"
            return parent

        def get_order_by_id(self, order_id, *args):
            return original if order_id == "old" else parent

    class Quotes:
        def get_stock_quotes(self, request):
            assert request.limit == 1
            return SimpleNamespace(
                data={
                    "NVDA": [
                        SimpleNamespace(bid_price=101.10, ask_price=101.12, timestamp=submitted)
                    ]
                }
            )

    lane = AlpacaPaperLane("ALPACA_PA2", tmp_path, Broker(), CrossLaneSymbolLock())
    ctx = exit_context(lane, child, {"signal": ("NVDA",)}, Quotes())
    assert ctx and ctx[:6] == (
        "NVDA",
        "SHORT",
        Decimal("101"),
        Decimal("101.11"),
        "RTH",
        "PROTECTIVE_EXIT",
    )
    child.replaces = None
    assert exit_context(lane, child, {"signal": ("NVDA",)}, Quotes()) is None


def test_supervised_four_tiers_only_ratchet_on_confirmed_fill(tmp_path: Path) -> None:
    client = _FakeTradingClient()
    lane = AlpacaPaperLane("ALPACA_PA3", tmp_path, client, CrossLaneSymbolLock())
    order = lane.submit_guarded_entry(
        symbol="NVDA", side="LONG", ref_price=Decimal("100"), session="PRE_MARKET"
    )
    assert order
    oid = order["broker_order_id"]
    client.confirmed[oid] = SimpleNamespace(
        filled_qty=10,
        filled_avg_price="100",
        status="filled",
        symbol="NVDA",
        qty=10,
        qty_available=4,
    )
    previous = lane.supervised_stops[oid].stop_price
    for last in ("101", "103", "105", "108"):
        assert lane.trigger_supervised_stop(oid, trigger_px=Decimal(last)) is None
        stop = lane.supervised_stops[oid].stop_price
        assert previous < stop < Decimal(last)
        previous = stop
    assert lane.trigger_supervised_stop(oid, trigger_px=previous)
    assert getattr(client.orders[-1], "qty", None) == 4


def test_paper_farm_non_overlapping_lanes_and_fail_closed_gates(tmp_path: Path) -> None:
    assert PAPER_ALPACA_ENDPOINT == "https://paper-api.alpaca.markets"
    assert set(ALPACA_LANE_PROFILES.keys()) == {"ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"}

    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    assert coord.ibkr.connection_spec["port"] == 4002

    lock = CrossLaneSymbolLock()
    assert lock.try_claim("SOXL", "ALPACA_PA1") is True
    assert lock.try_claim("SOXL", "ALPACA_PA2") is False
    lock.release("SOXL", "ALPACA_PA1")
    assert lock.try_claim("SOXL", "ALPACA_PA2") is True

    with pytest.raises(PermissionError):
        AlpacaPaperLane(
            "ALPACA_PA1", tmp_path, clients["ALPACA_PA1"], lock, live_execution_enabled=True
        )
    with pytest.raises(PermissionError):
        IbkrPaperAdapter(tmp_path, live_execution_enabled=True)

    etb = {"shortable": True, "easy_to_borrow": True, "borrow_source": "alpaca_paper_asset"}
    assert select_short_or_inverse_fallback(
        "SMCI", market_regime=-1, borrow_meta=etb, session="RTH"
    ) == ("SMCI", "SHORT", "DIRECT_SHORT_ETB")
    assert select_short_or_inverse_fallback(
        "SMCI", market_regime=-1, borrow_meta=None, session="RTH"
    ) == ("SOXS", "LONG", "INVERSE_HEDGE_SOXS")
    assert select_short_or_inverse_fallback(
        "SMCI", market_regime=-1, borrow_meta=None, session="RTH", sector_hint="QQQ"
    ) == ("SQQQ", "LONG", "INVERSE_HEDGE_SQQQ")

    # TOD volume scores the row without supplying the lane selector a rotation override.
    evidence = dict(MOVER_ADMISSION_EVIDENCE)
    evidence["tod_rvol"] = evidence.pop("rvol")
    routed = coord.dispatch_movers(
        [
            {**evidence, "symbol": "SOXL", "last_price": 32.0, **etb},
            {**evidence, "symbol": "SMCI", "last_price": 42.0, **etb},
            {**evidence, "symbol": "SOXS", "last_price": 24.0, **etb},
        ],
        macro_regime=1,
        session="RTH",
    )
    assert len(routed) == 3
    assert len({r["account"] for r in routed}) == 3
    assert len({r["symbol"] for r in routed}) == 3

    for acct, lane in coord.lanes.items():
        lane.write_status(equity=101_000.0, session="RTH")
        assert lane.status_path.is_file()
        assert lane.duckdb_path.is_file()
        assert acct in ALPACA_LANE_PROFILES


def test_performance_aggregator_and_finos_openbb_export(tmp_path: Path) -> None:
    import json

    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    for lane in coord.lanes.values():
        lane.counters.update(
            {"fills": 4, "auto_shorts": 1, "reverses": 2, "reentries": 1, "fast_sells": 3}
        )
        lane.write_status(equity=102_500.0, session="RTH")
        with duckdb.connect(str(lane.duckdb_path)) as conn:
            conn.execute("CREATE TABLE paper_roundtrips (ts_utc VARCHAR, realized_pnl_usd DOUBLE)")
            conn.execute("INSERT INTO paper_roundtrips VALUES ('2026-10-15T15:00:00Z', 125.5)")
    coord.ibkr.write_status(gateway_ready=True, equity=250_000.0)

    manifest = aggregate_paper_farm_performance(tmp_path)
    out_file = tmp_path / "paper_farm_live_performance_manifest.json"
    finos_file = tmp_path / "finos_paper_farm_performance.json"
    assert out_file.is_file()
    assert finos_file.is_file()
    assert manifest["paper_only"] is True
    assert manifest["live_execution_enabled"] is False
    assert manifest["summary"]["combined_equity_usd"] == 557_500.0
    assert manifest["summary"]["fills"] == 12
    assert manifest["summary"]["auto_shorts"] == 3
    assert manifest["summary"]["reverses"] == 6
    assert manifest["summary"]["reentries"] == 3
    assert manifest["summary"]["fast_sells"] == 9
    assert manifest["summary"]["realized_pnl_usd"] == 376.5
    finos = json.loads(finos_file.read_text(encoding="utf-8"))
    assert finos["plugin"] == "@finos-workspace/ag-grid@2.3.0"
    assert "data" not in finos
    assert "layout" not in finos
    assert finos["paper_only"] is True
    assert finos["live_execution_enabled"] is False
    assert len(finos["openbb_rows"]) == 4


def test_performance_aggregator_parses_v10_alpaca_status_fields(tmp_path: Path) -> None:
    import json

    for acct, eq, ent, sr, lfs, fs in (
        ("ALPACA_PA1", 802_953.45, 5, 11, 2, 1),
        ("ALPACA_PA2", 99_388.17, 3, 7, 1, 1),
        ("ALPACA_PA3", 118_644.72, 2, 4, 0, 2),
    ):
        (tmp_path / f"{acct.lower()}_live_automation_status.json").write_text(
            json.dumps(
                {
                    "account_alias": acct,
                    "strategy_profile": f"PROF_{acct}",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "equity": eq,
                    "daily_drawdown_pct": 0.0012,
                    "entries": ent,
                    "auto_shorts": 1,
                    "reverses": 1,
                    "reentries": 1,
                    "stop_replaces": sr,
                    "lossless_fast_sells": lfs,
                    "fast_scratches": fs,
                }
            ),
            encoding="utf-8",
        )
    manifest = aggregate_paper_farm_performance(tmp_path)
    assert manifest["summary"]["combined_equity_usd"] == pytest.approx(1_020_986.34)
    assert manifest["summary"]["entries"] == 10
    assert manifest["summary"]["stop_replaces"] == 22
    assert manifest["summary"]["fast_sells"] == 7
    assert manifest["summary"]["auto_shorts"] == 3
    assert manifest["summary"]["reverses"] == 3
    assert manifest["summary"]["reentries"] == 3
    assert manifest["per_lane"]["ALPACA_PA1"]["lane_id"] == "PROF_ALPACA_PA1"


def test_tca_implementation_shortfall_decimal_and_borrow_accrual() -> None:
    @given(
        side=st.sampled_from(["BUY", "SELL"]),
        decision_px=st.decimals(min_value="5.00", max_value="500.00", places=2),
        arrival_delta=st.decimals(min_value="-1.00", max_value="1.00", places=2),
        fill_delta=st.decimals(min_value="-1.00", max_value="1.00", places=2),
        horizon_delta=st.decimals(min_value="-1.00", max_value="1.00", places=2),
        order_qty=st.integers(min_value=10, max_value=500),
        fill_ratio=st.sampled_from([Decimal("0.5"), Decimal("1.0")]),
        comm_usd=st.decimals(min_value="0.00", max_value="5.00", places=2),
        borrow_rate=st.decimals(min_value="0.00", max_value="0.25", places=2),
    )
    @settings(max_examples=40, deadline=None)
    def _check_perold_identity(
        side: str,
        decision_px: Decimal,
        arrival_delta: Decimal,
        fill_delta: Decimal,
        horizon_delta: Decimal,
        order_qty: int,
        fill_ratio: Decimal,
        comm_usd: Decimal,
        borrow_rate: Decimal,
    ) -> None:
        arrival_px = max(Decimal("1.00"), decision_px + arrival_delta)
        fill_px = max(Decimal("1.00"), arrival_px + fill_delta)
        horizon_px = max(Decimal("1.00"), decision_px + horizon_delta)
        filled_qty = int(Decimal(order_qty) * fill_ratio)
        unfilled_qty = order_qty - filled_qty

        rec = compute_tca_record(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            broker_order_id="prop-1",
            symbol="NVDA",
            side=side,
            order_qty=order_qty,
            filled_qty=filled_qty,
            decision_price=decision_px,
            arrival_price=arrival_px,
            fill_price=fill_px,
            horizon_price=horizon_px,
            commission_usd=comm_usd,
            borrow_tier="HTB" if (side == "SELL" and borrow_rate > 0) else "ETB",
            annual_borrow_rate=borrow_rate if side == "SELL" else Decimal("0"),
            prior_close=decision_px,
            trade_date=date(2026, 10, 9),
        )
        s = Decimal("1") if side == "BUY" else Decimal("-1")
        expected_usd = (
            s * (fill_px - decision_px) * Decimal(filled_qty)
            + rec.commission_usd
            + rec.borrow_fee_usd
            + s * (horizon_px - decision_px) * Decimal(unfilled_qty)
        ).quantize(Decimal("0.000001"))
        assert rec.total_is_usd == expected_usd
        # A fill with its arrival quote always has both (None only without one, Audit 799).
        assert rec.delay_bps is not None and rec.execution_bps is not None
        assert rec.total_net_cost_bps == (
            rec.delay_bps
            + rec.execution_bps
            + rec.commission_bps
            + rec.borrow_bps
            + rec.opportunity_bps
        )

    _check_perold_identity()

    # BUY/SELL sign convention: worse fill -> positive IS bps cost; better fill -> negative IS bps.
    buy_cost = compute_tca_record(
        account="ALPACA_PA1",
        lane_id="L1_ORB_BURST",
        broker_order_id="b-1",
        symbol="SOXL",
        side="BUY",
        order_qty=100,
        arrival_price=Decimal("100.00"),
        fill_price=Decimal("100.10"),
    )
    assert buy_cost.implementation_shortfall_bps == Decimal("10.000000")

    buy_improve = compute_tca_record(
        account="ALPACA_PA1",
        lane_id="L1_ORB_BURST",
        broker_order_id="b-2",
        symbol="SOXL",
        side="BUY",
        order_qty=100,
        arrival_price=Decimal("100.00"),
        fill_price=Decimal("99.95"),
    )
    assert buy_improve.implementation_shortfall_bps == Decimal("-5.000000")

    sell_cost = compute_tca_record(
        account="ALPACA_PA1",
        lane_id="L1_ORB_BURST",
        broker_order_id="s-1",
        symbol="SOXL",
        side="SELL",
        order_qty=100,
        arrival_price=Decimal("100.00"),
        fill_price=Decimal("99.90"),
    )
    assert sell_cost.implementation_shortfall_bps == Decimal("10.000000")

    sell_improve = compute_tca_record(
        account="ALPACA_PA1",
        lane_id="L1_ORB_BURST",
        broker_order_id="s-2",
        symbol="SOXL",
        side="SELL",
        order_qty=100,
        arrival_price=Decimal("100.00"),
        fill_price=Decimal("100.05"),
    )
    assert sell_improve.implementation_shortfall_bps == Decimal("-5.000000")

    # Round-lot rounding and Friday 3-day borrow accrual vs Thursday 1-day accrual.
    assert round_lot_up(0) == 0
    assert round_lot_up(1) == 100
    assert round_lot_up(100) == 100
    assert round_lot_up(101) == 200
    assert borrow_accrual_days(trade_date=date(2026, 10, 8)) == 1  # Thursday
    assert borrow_accrual_days(trade_date=date(2026, 10, 9)) == 3  # Friday -> 3 calendar days

    etb_usd, etb_bps, _ = compute_short_borrow_accrual(
        qty=150,
        prior_close=Decimal("40.00"),
        annual_borrow_rate=Decimal("0"),
        trade_date=date(2026, 10, 9),
        borrow_tier="ETB",
    )
    assert etb_usd == Decimal("0") and etb_bps == Decimal("0")

    fri_usd, fri_bps, fri_days = compute_short_borrow_accrual(
        qty=150,
        prior_close=Decimal("36.00"),
        annual_borrow_rate=Decimal("0.18"),
        trade_date=date(2026, 10, 9),
        borrow_tier="HTB",
    )
    # round_lot_up(150)=200 -> 200 * 36 * 0.18 / 360 * 3 = 10.800000 USD
    assert fri_days == 3
    assert fri_usd == Decimal("10.800000")
    assert fri_bps == Decimal("20.000000")

    # Causal Polars backward ASOF join drops stale quotes & never matches future quotes.
    t0 = 1_760_000_000_000_000_000
    fills_df = pl.DataFrame(
        {
            "broker_order_id": ["fresh", "stale", "future_only"],
            "symbol": ["NVDA", "NVDA", "SMCI"],
            "ts_ns": [t0 + 2_000_000_000, t0 + 20_000_000_000, t0 + 1_000_000_000],
        }
    )
    quotes_df = pl.DataFrame(
        {
            "symbol": ["NVDA", "SMCI"],
            "ts_ns": [t0, t0 + 3_000_000_000],
            "bid_px": [Decimal("100.00"), Decimal("40.00")],
            "ask_px": [Decimal("100.04"), Decimal("40.04")],
        }
    )
    matched = join_fills_with_quotes_asof(fills_df, quotes_df, max_staleness_ns=5_000_000_000)
    assert matched["broker_order_id"].to_list() == ["fresh"]
    assert matched["arrival_mid"].to_list() == [Decimal("100.02")]


def test_extended_hours_stop_supervision_and_submit_vs_fill_separation(tmp_path: Path) -> None:
    client = _FakeTradingClient()
    lock = CrossLaneSymbolLock()
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, client, lock)

    rth_res = lane.submit_guarded_entry(
        symbol="NVDA", side="LONG", ref_price=Decimal("100.00"), session="RTH", now_s=1000.0
    )
    pre_res = lane.submit_guarded_entry(
        symbol="SOXL", side="LONG", ref_price=Decimal("40.00"), session="PRE_MARKET", now_s=1001.0
    )
    aft_res = lane.submit_guarded_entry(
        symbol="SMCI",
        side="SHORT",
        ref_price=Decimal("50.00"),
        session="AFTER_HOURS",
        now_s=1002.0,
        best_bid=Decimal("50"),
        best_ask=Decimal("50.02"),
        quote_time=datetime.fromtimestamp(1002, UTC),
    )
    assert rth_res is not None and pre_res is not None and aft_res is not None

    # Submit-vs-fill separation: 3 orders submitted, 0 confirmed fills until broker confirmation!
    assert lane.counters["orders_submitted"] == 3
    assert lane.counters["fills"] == 0
    assert lane.counters["extended_hours_orders"] == 2
    assert lane.counters["extended_hours_protected"] == 2

    # RTH attaches native OTO stop; PRE_MARKET & AFTER_HOURS attach fail-closed supervision.
    assert rth_res["protective_stop_mode"] == "NATIVE_OTO_STOP"
    assert getattr(client.orders[0], "order_class", None) == OrderClass.OTO
    assert getattr(client.orders[0], "extended_hours", None) is False

    for idx, res, ref_px in (
        (1, pre_res, Decimal("40.00")),
        (2, aft_res, Decimal("50.00")),
    ):
        assert res["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
        assert getattr(client.orders[idx], "extended_hours", None) is True
        assert getattr(client.orders[idx], "order_class", None) is None
        sup = lane.supervised_stops[res["broker_order_id"]]
        assert sup.protective_stop_mode == "COLLARED_STOP_LIMIT_SUPERVISED"
        assert sup.collar_bps == Decimal("35")
        loss_pct = abs(ref_px - sup.stop_price) / ref_px
        assert Decimal("0") < loss_pct <= MAX_STOP_LOSS_PCT
        if sup.side == "LONG":
            assert sup.stop_limit_price < sup.stop_price < ref_px
        else:
            assert sup.stop_limit_price > sup.stop_price > ref_px

    # Crossing the stop of an unfilled parent must not open a short.
    assert lane.trigger_supervised_stop(pre_res["broker_order_id"], trigger_px=Decimal("1")) is None
    client.confirmed[pre_res["broker_order_id"]] = SimpleNamespace(
        symbol="SOXL",
        filled_qty=pre_res["qty"],
        filled_avg_price="40.04",
        status="filled",
        qty=pre_res["qty"],
        qty_available=pre_res["qty"],
    )
    # Confirming one broker fill increments confirmed fills strictly to 1 (not 3).
    tca = lane.record_broker_fill(
        broker_order_id=pre_res["broker_order_id"],
        symbol="SOXL",
        side="LONG",
        order_qty=pre_res["qty"],
        arrival_price=Decimal("40.00"),
        fill_price=Decimal("40.04"),
        session="PRE_MARKET",
    )
    assert lane.counters["fills"] == 1
    assert tca.protective_stop_mode == "COLLARED_STOP_LIMIT_SUPERVISED"

    # Triggering supervised stop submits a collared extended-hours protective exit order.
    pre_sup = lane.supervised_stops[pre_res["broker_order_id"]]
    assert (
        lane.trigger_supervised_stop(
            pre_res["broker_order_id"],
            trigger_px=pre_sup.stop_price + Decimal("0.20"),
            now_s=1003.0,
        )
        is None
    )
    exit_res = lane.trigger_supervised_stop(
        pre_res["broker_order_id"],
        trigger_px=pre_sup.stop_price,
        now_s=1004.0,
    )
    assert exit_res is not None
    assert exit_res["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert lane.supervised_stops[pre_res["broker_order_id"]].status == "TRIGGERED"

    with duckdb.connect(str(lane.duckdb_path), read_only=True) as conn:
        sup_cnt = conn.execute("SELECT COUNT(*) FROM paper_supervised_stops").fetchone()
        assert sup_cnt is not None and sup_cnt[0] >= 3


def test_ibkr_rate_budget_alignment_and_zero_live_port_guard(tmp_path: Path) -> None:
    ibkr = IbkrPaperAdapter(tmp_path)
    assert ibkr.paper_only is True
    assert ibkr.live_execution_enabled is False
    assert ibkr.port == 4002
    assert ibkr.connection_spec["port"] == 4002
    assert ibkr.rate_budget_max_rpm == IBKR_PAPER_MAX_RPM == 3000
    assert ibkr.rate_budget.max_rpm == 3000
    assert ibkr.rate_budget.exit_reserve_rpm == 300
    assert ibkr.node_config.risk_engine is not None
    assert ibkr.node_config.risk_engine.bypass is False
    assert ibkr.node_config.risk_engine.max_order_submit_rate == "50/00:00:01"

    # Entry traffic cannot consume the 10% (300 rpm) protective exit reserve.
    for i in range(2700):
        assert ibkr.rate_budget.try_consume(2000.0 + i * 0.001, is_exit=False) is True
    assert ibkr.rate_budget.try_consume(2003.0, is_exit=False) is False
    assert ibkr.rate_budget.try_consume(2003.0, is_exit=True) is True

    # Zero live ports and zero live-execution override.
    for forbidden_port in (4001, 7496, 8798, 8796):
        with pytest.raises(ValueError, match="Refused IBKR port"):
            IbkrPaperAdapter(tmp_path, port=forbidden_port)
    with pytest.raises(PermissionError):
        IbkrPaperAdapter(tmp_path, paper_only=False)
    with pytest.raises(PermissionError):
        IbkrPaperAdapter(tmp_path, live_execution_enabled=True)


def test_otel_prometheus_telemetry_export_without_custom_http_server(tmp_path: Path) -> None:
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    pa1 = coord.lanes["ALPACA_PA1"]
    sub = pa1.submit_guarded_entry(
        symbol="SOXL", side="LONG", ref_price=Decimal("40.00"), session="PRE_MARKET", now_s=3000.0
    )
    assert sub is not None
    pa1.record_broker_fill(
        broker_order_id=sub["broker_order_id"],
        symbol="SOXL",
        side="LONG",
        order_qty=sub["qty"],
        arrival_price=Decimal("40.00"),
        fill_price=Decimal("40.02"),
        commission_usd=Decimal("0.20"),
        session="PRE_MARKET",
    )
    pa1.write_status(equity=100_500.0, session="PRE_MARKET")
    coord.ibkr.write_status(gateway_ready=True, equity=200_000.0)

    prom_path = tmp_path / "paper_farm_metrics.prom"
    manifest = aggregate_paper_farm_performance(tmp_path, prom_output_path=prom_path)
    telemetry = record_paper_farm_telemetry(manifest, prom_output_path=prom_path)

    assert telemetry["paper_only"] is True
    assert telemetry["live_execution_enabled"] is False
    assert telemetry["custom_http_server"] is False
    assert telemetry["otel_otlp_exported"] is False
    assert prom_path.is_file()

    prom_text = telemetry["prometheus_text"]
    assert prom_text == prom_path.read_text(encoding="utf-8")
    for metric_name in (
        "tier0_paper_farm_combined_equity_usd",
        "tier0_paper_farm_combined_tca_mean_is_bps",
        "tier0_paper_farm_combined_tca_p95_is_bps",
        "tier0_paper_farm_combined_tca_borrow_fee_usd",
        "tier0_paper_farm_combined_extended_hours_protected_ratio",
        "tier0_paper_farm_combined_submitted_vs_filled_ratio",
        "tier0_paper_farm_orders_submitted_total",
        "tier0_paper_farm_fills_confirmed_total",
    ):
        assert metric_name in prom_text

    expected_otel = {
        "tier0.paper_farm.equity_usd",
        "tier0.paper_farm.tca.mean_is_bps",
        "tier0.paper_farm.tca.p95_is_bps",
        "tier0.paper_farm.tca.borrow_fee_usd",
        "tier0.paper_farm.extended_hours.protected_ratio",
        "tier0.paper_farm.submitted_vs_filled_ratio",
        "tier0.paper_farm.orders_submitted",
        "tier0.paper_farm.fills_confirmed",
    }
    assert expected_otel <= set(telemetry["otel_metric_names"])
    assert telemetry["otel_data_points"] >= len(expected_otel)

    perf_src = (
        Path(__file__).resolve().parent.parent / "src" / "tier0_sota" / "live" / "performance.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("start_http_server", "HTTPServer", "http.server", "fastapi", "uvicorn"):
        assert forbidden not in perf_src


def test_tca_duckdb_persistence_and_performance_manifest_aggregation(tmp_path: Path) -> None:
    import json

    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)

    pa1 = coord.lanes["ALPACA_PA1"]
    pa2 = coord.lanes["ALPACA_PA2"]
    pa3 = coord.lanes["ALPACA_PA3"]

    s1 = pa1.submit_guarded_entry(
        symbol="NVDA", side="LONG", ref_price=Decimal("100.00"), session="RTH", now_s=4000.0
    )
    s2 = pa2.submit_guarded_entry(
        symbol="SOXL", side="LONG", ref_price=Decimal("40.00"), session="PRE_MARKET", now_s=4001.0
    )
    s3 = pa3.submit_guarded_entry(
        symbol="SMCI",
        side="SHORT",
        ref_price=Decimal("50.00"),
        session="AFTER_HOURS",
        now_s=4002.0,
        best_bid=Decimal("50"),
        best_ask=Decimal("50.02"),
        quote_time=datetime.fromtimestamp(4002, UTC),
    )
    # Submit an additional order that remains unfilled to prove submitted_vs_filled_ratio < 1.0.
    s4 = pa1.submit_guarded_entry(
        symbol="AMD", side="LONG", ref_price=Decimal("150.00"), session="RTH", now_s=4003.0
    )
    assert s1 and s2 and s3 and s4

    pa1.record_broker_fill(
        broker_order_id=s1["broker_order_id"],
        symbol="NVDA",
        side="LONG",
        order_qty=100,
        arrival_price=Decimal("100.00"),
        fill_price=Decimal("100.02"),  # +2.0 bps IS
        commission_usd=Decimal("0.40"),
        session="RTH",
        markout_60s_bps=Decimal("3.5"),
    )
    pa2.record_broker_fill(
        broker_order_id=s2["broker_order_id"],
        symbol="SOXL",
        side="LONG",
        order_qty=100,
        arrival_price=Decimal("40.00"),
        fill_price=Decimal("40.02"),  # +5.0 bps IS
        commission_usd=Decimal("0.16"),
        session="PRE_MARKET",
        markout_60s_bps=Decimal("1.5"),
    )
    pa3.record_broker_fill(
        broker_order_id=s3["broker_order_id"],
        symbol="SMCI",
        side="SHORT",
        order_qty=150,
        arrival_price=Decimal("50.00"),
        fill_price=Decimal("49.95"),  # +10.0 bps IS (sold below arrival)
        commission_usd=Decimal("0.30"),
        borrow_tier="HTB",
        annual_borrow_rate=Decimal("0.18"),
        prior_close=Decimal("50.00"),
        trade_date=date(2026, 10, 9),  # Friday -> 3 days, round_lot_up(150)=200 -> $15.00
        session="AFTER_HOURS",
        markout_60s_bps=Decimal("-2.0"),
    )

    pa1.write_status(equity=101_000.0, session="RTH")
    pa2.write_status(equity=102_000.0, session="PRE_MARKET")
    pa3.write_status(equity=103_000.0, session="AFTER_HOURS")
    coord.ibkr.write_status(gateway_ready=True, equity=200_000.0)

    # Verify isolated DuckDB DECIMAL(18, 6) persistence on PA3.
    with duckdb.connect(str(pa3.duckdb_path), read_only=True) as conn:
        row = conn.execute(
            "SELECT implementation_shortfall_bps, borrow_fee_usd, borrow_days, "
            "protective_stop_mode FROM paper_tca_fills"
        ).fetchone()
        assert row is not None
        assert row[0] == Decimal("10.000000")
        assert row[1] == Decimal("15.000000")
        assert row[2] == 3
        assert row[3] == "COLLARED_STOP_LIMIT_SUPERVISED"

    manifest = aggregate_paper_farm_performance(tmp_path)
    summary = manifest["summary"]
    tca_summary = manifest["tca_summary"]
    finos = json.loads((tmp_path / "finos_paper_farm_performance.json").read_text(encoding="utf-8"))

    # IS samples = [2.0, 5.0, 10.0] -> mean = 17/3 = 5.666667, p95 = 5 + 0.9*(10-5) = 9.5
    assert summary["orders_submitted"] == 4
    assert summary["fills"] == 3
    assert summary["tca_fills_count"] == 3
    assert summary["mean_is_bps"] == pytest.approx(5.666667, rel=1e-5)
    assert summary["p95_is_bps"] == pytest.approx(9.5, rel=1e-5)
    assert summary["total_borrow_fee_usd"] == pytest.approx(15.0, rel=1e-6)
    assert summary["extended_hours_protected_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert summary["submitted_vs_filled_ratio"] == pytest.approx(0.75, rel=1e-6)

    assert tca_summary["mean_is_bps"] == summary["mean_is_bps"]
    assert tca_summary["p95_is_bps"] == summary["p95_is_bps"]
    assert tca_summary["total_borrow_fee_usd"] == summary["total_borrow_fee_usd"]
    assert tca_summary["extended_hours_protected_ratio"] == 1.0
    assert tca_summary["submitted_vs_filled_ratio"] == 0.75

    assert finos["summary"]["mean_is_bps"] == summary["mean_is_bps"]
    assert finos["summary"]["p95_is_bps"] == summary["p95_is_bps"]
    assert finos["summary"]["total_borrow_fee_usd"] == summary["total_borrow_fee_usd"]
    assert finos["summary"]["extended_hours_protected_ratio"] == 1.0
    assert finos["summary"]["submitted_vs_filled_ratio"] == 0.75
    assert finos["tca_summary"]["tca_fills_count"] == 3


def test_sync_broker_fills_idempotent_with_sip_quotes_and_29col_duckdb(tmp_path: Path) -> None:
    from datetime import timedelta

    t_sub = datetime(2026, 10, 15, 15, 0, 0, tzinfo=UTC)
    t_fill = t_sub + timedelta(seconds=10)
    t_mk60 = t_fill + timedelta(seconds=60)

    class _SyncTradingClient(_FakeTradingClient):
        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(equity="105432.10", last_equity="105000.00")

        def get_all_positions(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(symbol="SOXL", qty="100")]

        def get_orders(self, _req: object) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    id="fill-ord-1",
                    symbol="SOXL",
                    side="buy",
                    qty="100",
                    filled_qty="100",
                    filled_avg_price="40.02",
                    status="filled",
                    submitted_at=t_sub,
                    filled_at=t_fill,
                    type="market",
                    extended_hours=False,
                ),
                SimpleNamespace(
                    id="canceled-ord-2",
                    symbol="NVDA",
                    side="buy",
                    qty="10",
                    filled_qty="0",
                    filled_avg_price=None,
                    status="canceled",
                    submitted_at=t_sub,
                    filled_at=None,
                    type="limit",
                    extended_hours=False,
                ),
            ]

    class _SyncDataClient:
        def get_stock_quotes(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "SOXL": [
                        SimpleNamespace(timestamp=t_sub, bid_price=39.99, ask_price=40.01),
                        SimpleNamespace(timestamp=t_fill, bid_price=39.99, ask_price=40.01),
                        SimpleNamespace(timestamp=t_mk60, bid_price=40.05, ask_price=40.07),
                    ]
                }
            )

    # Pre-create a 29-column paper_tca_fills table (with legacy execution_id) to prove compatibility
    db_path = tmp_path / "paper_lane_pa1.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
            "symbol VARCHAR, side VARCHAR, session VARCHAR, route VARCHAR, "
            "protective_stop_mode VARCHAR, order_qty DECIMAL(18, 6), filled_qty DECIMAL(18, 6), "
            "decision_price DECIMAL(18, 6), arrival_price DECIMAL(18, 6), "
            "fill_price DECIMAL(18, 6), horizon_price DECIMAL(18, 6), "
            "delay_bps DECIMAL(18, 6), execution_bps DECIMAL(18, 6), "
            "implementation_shortfall_bps DECIMAL(18, 6), commission_usd DECIMAL(18, 6), "
            "commission_bps DECIMAL(18, 6), borrow_fee_usd DECIMAL(18, 6), "
            "borrow_bps DECIMAL(18, 6), opportunity_bps DECIMAL(18, 6), "
            "total_net_cost_bps DECIMAL(18, 6), total_is_usd DECIMAL(18, 6), "
            "borrow_tier VARCHAR, borrow_days INTEGER, markout_60s_bps DECIMAL(18, 6), "
            "execution_id VARCHAR)"
        )

    lock = CrossLaneSymbolLock()
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, _SyncTradingClient(), lock)
    rep1 = lane.sync_broker_fills_and_status(data_client=_SyncDataClient())
    assert rep1["equity"] == pytest.approx(105432.10)
    assert rep1["open_positions_count"] == 1
    assert rep1["newly_recorded_tca_fills"] == 1
    assert rep1["sip_quoted_fills"] == 1
    assert rep1["total_tca_fills_duckdb"] == 1

    # Second call is idempotent: 0 newly recorded fills, still 1 total row in DuckDB
    rep2 = lane.sync_broker_fills_and_status(data_client=_SyncDataClient())
    assert rep2["newly_recorded_tca_fills"] == 0
    assert rep2["total_tca_fills_duckdb"] == 1

    with duckdb.connect(str(db_path), read_only=True) as conn:
        row = conn.execute(
            "SELECT implementation_shortfall_bps, markout_60s_bps FROM paper_tca_fills"
        ).fetchone()
        assert row is not None
        # BUY fill at 40.02 vs arrival mid 40.00 -> +5.0 bps IS; +60s mid 40.06 -> ~+9.995 bps
        assert row[0] == Decimal("5.000000")
        assert row[1] > Decimal("9.0")


def test_overnight_rejects_symbol_without_overnight_tradable(tmp_path: Path, monkeypatch) -> None:
    fixed_now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    stop = threading.Event()
    asset_lookups: list[str] = []

    class Broker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.identity = uuid4()

        def get_account(self):
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self):
            return []

        def get_orders(self, request):
            return []

        def get_asset(self, symbol):
            asset_lookups.append(symbol)
            return SimpleNamespace(tradable=True, attributes=[])

    brokers = {acct: Broker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)

    class Stream:
        def __init__(self, *args, feed) -> None:
            self.feed = feed
            self.subscribed = threading.Event()

        def subscribe_trades(self, callback, *symbols) -> None:
            self.callback = callback
            if "NVDA" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if self.feed.value == "boats":
                asyncio.run(
                    self.callback(SimpleNamespace(symbol="NVDA", price=100, timestamp=fixed_now))
                )
                stop.set()
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    now = fixed_now.isoformat()
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "NVDA",
                        **MOVER_ADMISSION_EVIDENCE,
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        "bar_close_utc": now,
                        "natr_pct": 0.012,
                        "last_price": 100,
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", Stream)
    # Item 835: the quote is tested before the account refresh, so the print needs a quote to
    # get as far as the asset test this case is about.
    good_quote = SimpleNamespace(bid_price=100.0, ask_price=100.01, timestamp=fixed_now)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda: SimpleNamespace(
            data_client=SimpleNamespace(get_stock_latest_quote=lambda _req: {"NVDA": good_quote})
        ),
    )
    _anchor_execution_clock(monkeypatch, fixed_now)
    execution.run_execution(tmp_path, stop=stop)
    assert "NVDA" in asset_lookups
    assert all(len(b.orders) == 0 for b in brokers.values())


def test_exit_context_skips_orphaned_404_client_order_id(tmp_path: Path) -> None:
    submitted = datetime(2026, 11, 25, 15, 0, tzinfo=UTC)
    child = SimpleNamespace(
        id="child-1",
        replaces=None,
        symbol="NVDA",
        stop_price="101",
        client_order_id="leg-1",
        submitted_at=submitted,
        side=SimpleNamespace(value="sell"),
    )
    parent = SimpleNamespace(id="parent-id", side=SimpleNamespace(value="buy"), legs=[child])

    class Broker(_FakeTradingClient):
        def get_order_by_client_id(self, cid):
            if cid == "signal-missing":
                raise APIError(
                    "missing", http_error=SimpleNamespace(response=SimpleNamespace(status_code=404))
                )
            return parent

        def get_order_by_id(self, order_id, *args):
            return parent

    class Quotes:
        def get_stock_quotes(self, request):
            return SimpleNamespace(
                data={
                    "NVDA": [
                        SimpleNamespace(bid_price=101.10, ask_price=101.12, timestamp=submitted)
                    ]
                }
            )

    lane = AlpacaPaperLane("ALPACA_PA2", tmp_path, Broker(), CrossLaneSymbolLock())
    ctx = exit_context(
        lane, child, {"signal-missing": ("NVDA",), "signal-live": ("NVDA",)}, Quotes()
    )
    assert ctx is not None and ctx[0] == "NVDA" and ctx[1] == "SHORT"


def test_read_duckdb_counts_falls_back_on_lock_error(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "paper_lane_pa1.duckdb"
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, _FakeTradingClient(), CrossLaneSymbolLock())
    lane.record_broker_fill(
        broker_order_id="ord-lock-1",
        symbol="SOXL",
        side="BUY",
        order_qty=10,
        arrival_price=Decimal("40.00"),
        fill_price=Decimal("40.04"),
        session="RTH",
        execution_id="exec-lock-1",
    )
    real_connect = duckdb.connect

    def _connect(path: str | Path = ":memory:", *, read_only: bool = False):
        if Path(path) == db_path:
            raise duckdb.IOException("simulated writer lock")
        return real_connect(str(path), read_only=read_only)

    monkeypatch.setattr(duckdb, "connect", _connect)
    counts = _read_duckdb_counts(db_path)
    assert counts["tca_fills_count"] == 1


def test_paper_farm_start_loop_uses_zero_window_pythonw() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ps1_text = (repo_root / "scripts" / "run_live_paper_farm.ps1").read_text(encoding="utf-8")
    pyw_path = repo_root / "scripts" / "paper_farm_loop_hidden.pyw"
    assert pyw_path.is_file()
    pyw_text = pyw_path.read_text(encoding="utf-8")

    assert ".venv\\Scripts\\pythonw.exe" in ps1_text
    assert "paper_farm_loop_hidden.pyw" in ps1_text
    assert "-WindowStyle Hidden" not in ps1_text
    assert "CREATE_NO_WINDOW = 0x08000000" in pyw_text
    assert "shell=True" not in pyw_text
    assert "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" in pyw_text
    assert "timeout=55.0 if args.observe else None" in pyw_text
    assert "paper-farm-observe.lock" in pyw_text
    assert "paper-farm-execution.lock" in pyw_text
    assert "paper-farm-execution-health.json" in pyw_text
    assert "_active_forbidden_tcp_ports" in pyw_text


def test_hidden_launcher_detects_remote_forbidden_ports() -> None:
    import importlib.machinery
    import importlib.util

    pyw_path = Path(__file__).resolve().parents[1] / "scripts" / "paper_farm_loop_hidden.pyw"
    loader = importlib.machinery.SourceFileLoader("paper_farm_loop_hidden", str(pyw_path))
    spec = importlib.util.spec_from_loader("paper_farm_loop_hidden", loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample_netstat = (
        "  Proto  Local Address          Foreign Address        State           PID\n"
        "  TCP    10.0.0.5:51234         203.0.113.10:4001      ESTABLISHED     1234\n"
        "  TCP    127.0.0.1:4002         0.0.0.0:0              LISTENING       5678\n"
    )
    ports = mod._parse_windows_netstat_ports(sample_netstat)
    assert 4001 in ports and 4002 in ports

    proc_tcp = (
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt uid\n"
        "   0: 0100007F:C350 0A000002:1D48 01 00000000:00000000 00:00000000 00000000 1000\n"
    )
    assert 7496 in mod._parse_proc_net_tcp_ports(proc_tcp)


def test_paper_lane_preserves_intraday_drawdown_latch_and_rejects_non_paper_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = mock.Mock(wraps=datetime)
    clock.now.side_effect = datetime(2026, 12, 1, 15, tzinfo=UTC).astimezone
    monkeypatch.setattr(pf, "datetime", clock)

    class _EquityClient(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.equity = "98000.00"
            self.last_equity = "100000.00"

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(equity=self.equity, last_equity=self.last_equity)

        def get_all_positions(self) -> list[object]:
            return []

        def get_orders(self, _req: object) -> list[object]:
            return []

    client = _EquityClient()
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, client, CrossLaneSymbolLock())
    lane.sync_broker_fills_and_status()
    assert lane.breaker.tripped is True

    # Equity rebounds intra-day: latch MUST remain tripped on subsequent syncs today.
    client.equity = "101000.00"
    lane.sync_broker_fills_and_status()
    assert lane.breaker.tripped is True
    assert lane.breaker.allow_entry() is False

    # Non-paper injected clients must be refused fail-closed in both coordinator and lane.
    non_paper_flag = SimpleNamespace(_sandbox=False)
    non_paper_url = SimpleNamespace(_base_url="https://not-paper.example.com")
    for bad in (non_paper_flag, non_paper_url):
        with pytest.raises(PermissionError):
            AlpacaPaperLane("ALPACA_PA1", tmp_path, bad, CrossLaneSymbolLock())
        with pytest.raises(PermissionError):
            PaperFarmCoordinator(tmp_path, alpaca_clients={"ALPACA_PA1": bad})


def test_tca_slippage_guards_rth_5bps_collar_and_quote_microstructure(tmp_path: Path) -> None:
    client = _FakeTradingClient()
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, client, CrossLaneSymbolLock())
    res = lane.submit_guarded_entry(
        symbol="NVDA", side="LONG", ref_price=Decimal("100.00"), session="RTH", now_s=5000.0
    )
    assert res is not None
    # Default RTH collar is tightened to 5 bps (100.05) rather than 30 bps (100.30).
    assert Decimal(str(res["limit_price"])) == Decimal("100.05")
    with pytest.raises(ValueError, match="rth_entry_collar_pct"):
        lane.submit_guarded_entry(
            symbol="AMD",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="RTH",
            rth_entry_collar_pct=Decimal("0.0030"),
        )

    # Reject sub-$10 tick-floor traps ($3.66 STLA, $4.65 FLNC) and wide spreads.
    assert (
        execution.quote_microstructure_allows_entry(Decimal("3.66"), Decimal("3.67"), "RTH")
        is False
    )
    assert (
        execution.quote_microstructure_allows_entry(Decimal("4.65"), Decimal("4.66"), "RTH")
        is False
    )
    assert (
        execution.quote_microstructure_allows_entry(Decimal("100.00"), Decimal("100.20"), "RTH")
        is False
    )
    assert (
        execution.quote_microstructure_allows_entry(Decimal("100.00"), Decimal("100.01"), "RTH")
        is True
    )
    assert (
        execution.quote_microstructure_allows_entry(
            Decimal("31.20"), Decimal("31.28"), "PRE_MARKET"
        )
        is True
    )
    assert (
        execution.quote_microstructure_allows_entry(
            Decimal("31.20"), Decimal("31.40"), "PRE_MARKET"
        )
        is False
    )


def test_high_throughput_order_handle_3600_rpm_burst_and_24x5_parity(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)

    # 24/5 session parity on IBKR :4002 adapter
    for sess, exp_stop_type, exp_outside, exp_collar in (
        ("RTH", "STOP_MARKET", False, 0.0),
        ("PRE_MARKET", "STOP_LIMIT", True, 35.0),
        ("AFTER_HOURS", "STOP_LIMIT", True, 35.0),
        ("OVERNIGHT", "STOP_LIMIT", True, 50.0),
    ):
        plan = coord.ibkr.plan_guarded_order(
            symbol=f"S{sess[:3]}",
            side="LONG",
            ref_price=Decimal("100.00"),
            session=sess,
            now_s=100.0,
        )
        assert plan is not None
        assert plan["paper_only"] is True and plan["live_execution_enabled"] is False
        assert plan["entry_order_type"] == "LIMIT"
        assert plan["stop_order_type"] == exp_stop_type
        assert plan["outside_rth"] is exp_outside
        assert plan["limit_collar_bps"] == exp_collar
        loss_pct = (Decimal(str(plan["limit_price"])) - Decimal(str(plan["stop_price"]))) / Decimal(
            str(plan["limit_price"])
        )
        assert Decimal("0") < loss_pct <= MAX_STOP_LOSS_PCT

    # Invalid symbol / non-positive price fail closed without leaking CrossLaneSymbolLock.
    assert (
        coord.ibkr.plan_guarded_order(
            symbol="   ", side="LONG", ref_price=Decimal("50.00"), session="RTH", now_s=105.0
        )
        is None
    )
    assert (
        coord.ibkr.plan_guarded_order(
            symbol="BADPX", side="LONG", ref_price=Decimal("0"), session="RTH", now_s=105.0
        )
        is None
    )
    assert "" not in coord.symbol_lock.snapshot()
    assert "BADPX" not in coord.symbol_lock.snapshot()

    # Multi-threaded CrossLaneSymbolLock contention: strictly one winner per symbol.
    lock_coord = PaperFarmCoordinator(
        tmp_path / "mt", alpaca_clients={a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(
                lock_coord.ibkr.plan_guarded_order,
                symbol="CONTEND",
                side="LONG",
                ref_price=Decimal("50.00"),
                session="RTH",
                now_s=200.0,
            )
            for _ in range(16)
        ]
        winners = [f.result() for f in futs if f.result() is not None]
    assert len(winners) == 1

    # 3,400-symbol burst across IBKR (3,000 rpm) + PA1..PA3 (3x200 rpm) = 3,600 rpm combined:
    # must admit exactly 2,700 (IBKR) + 540 (PA1..PA3) = 3,240 entries (>= 1,000 rpm target)
    # with zero symbol overlap while strictly preserving all 360 protective exit reserve slots!
    burst_coord = PaperFarmCoordinator(
        tmp_path / "burst", alpaca_clients={a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    )
    etb = {"shortable": True, "easy_to_borrow": True, "borrow_source": "alpaca_paper_asset"}
    entries = [
        {"symbol": f"SYM{i:04d}", "last_price": 50.0, "extreme_mover_eligible": True, **etb}
        for i in range(3400)
    ]
    res = burst_coord.dispatch_high_throughput(entries, macro_regime=1, session="RTH", now_s=9000.0)
    assert res["combined_max_rpm"] == 3600
    assert res["combined_exit_reserve_rpm"] == 360
    assert res["admitted_count"] == 3240
    assert res["rejected_count"] == 160
    assert res["by_account"]["IBKR_DU_4002"] == 2700
    assert res["by_account"]["ALPACA_PA1"] == 180
    assert res["by_account"]["ALPACA_PA2"] == 180
    assert res["by_account"]["ALPACA_PA3"] == 180
    admitted_syms = [r["symbol"] for r in res["admitted"]]
    assert len(admitted_syms) == len(set(admitted_syms))

    # Even after entry saturation, protective exits MUST still be admitted from the 10% reserve.
    exit_plan = burst_coord.ibkr.plan_guarded_order(
        symbol="SYM0001",
        side="SHORT",
        ref_price=Decimal("50.00"),
        session="RTH",
        now_s=9001.0,
        is_exit=True,
    )
    assert exit_plan is not None and exit_plan["is_exit"] is True
    assert exit_plan["entry_order_type"] == "MARKET"
    for lane in burst_coord.lanes.values():
        assert lane.rate_budget.try_consume(9001.0, is_exit=False) is False
        assert lane.rate_budget.try_consume(9001.0, is_exit=True) is True

    # Non-finite quote prices reject cleanly without crashing dispatch_high_throughput.
    bad_res = burst_coord.dispatch_high_throughput(
        [{"symbol": "NANPX", "last_price": "nan", "extreme_mover_eligible": True, **etb}],
        macro_regime=1,
        session="RTH",
        now_s=9002.0,
    )
    assert bad_res["admitted_count"] == 0 and bad_res["rejected_count"] == 1


def test_cost_calibration_allows_liquid_ge10_and_fails_closed_on_adverse(tmp_path: Path) -> None:
    path = tmp_path / "tca_calibration_manifest.json"
    live_style_liquid_ok = {
        "schema_version": "tier0.tca-calibration-manifest.v1",
        "paper_only": True,
        "live_execution_enabled": False,
        "duckdb_errors": [],
        "duckdb_tca_rows": 149,
        "realized_mean_is_bps": 9.3403,
        "parity_within_2x_envelope": False,
        "liquid_ge10_tca_rows": 85,
        "liquid_ge10_mean_is_bps": 7.2479,
        "liquid_ge10_within_2x_envelope": True,
        "min_liquid_entry_price_usd": 10.0,
    }
    path.write_text(json.dumps(live_style_liquid_ok), encoding="utf-8")
    assert execution.cost_calibration_allows_entry(tmp_path) is True

    # Fail-closed cases: adverse liquid TCA (even if all-fills parity is True), 0 liquid rows,
    # sub-$10 threshold, bool spoofing, non-paper flags, duckdb_errors, or wrong schema.
    fail_cases = [
        live_style_liquid_ok | {"liquid_ge10_within_2x_envelope": False},
        live_style_liquid_ok
        | {"parity_within_2x_envelope": True, "liquid_ge10_within_2x_envelope": False},
        live_style_liquid_ok | {"liquid_ge10_tca_rows": 0},
        live_style_liquid_ok | {"liquid_ge10_tca_rows": True},
        live_style_liquid_ok | {"min_liquid_entry_price_usd": 9.99},
        live_style_liquid_ok | {"min_liquid_entry_price_usd": None},
        live_style_liquid_ok | {"paper_only": False},
        live_style_liquid_ok | {"live_execution_enabled": True},
        live_style_liquid_ok | {"duckdb_errors": ["paper_lane_pa1.duckdb:IOException"]},
        live_style_liquid_ok | {"schema_version": "tier0.tca-calibration-manifest.v0"},
    ]
    for bad_receipt in fail_cases:
        path.write_text(json.dumps(bad_receipt), encoding="utf-8")
        assert execution.cost_calibration_allows_entry(tmp_path) is False


def test_situation_aware_lane_routing_and_no_admission_while_a_lane_has_no_read_room(
    tmp_path: Path, monkeypatch
) -> None:
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)

    # 1. Preferred profile mapping across all 3 situations + boundaries.
    pa3_inv = select_situation_lane(
        coord.lanes, origin="INVERSE_HEDGE_SOXS", natr_pct=0.045, rvol_normalized=5.0
    )
    assert pa3_inv is not None and pa3_inv.account == "ALPACA_PA3"

    pa3_tight = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.015, rvol_normalized=2.0
    )
    assert pa3_tight is not None and pa3_tight.account == "ALPACA_PA3"

    pa1_rvol = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.022, rvol_normalized=3.0
    )
    assert pa1_rvol is not None and pa1_rvol.account == "ALPACA_PA1"

    pa1_wide = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.031, rvol_normalized=1.6
    )
    assert pa1_wide is not None and pa1_wide.account == "ALPACA_PA1"

    pa2_struct = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.030, rvol_normalized=2.5
    )
    assert pa2_struct is not None and pa2_struct.account == "ALPACA_PA2"

    # 2. PAPER K2 record-only stays on preferred lane; account gates enforce deterministic fallback.
    coord.lanes["ALPACA_PA1"].breaker.tripped = True
    assert coord.lanes["ALPACA_PA1"].is_under_paper_breaker_override is True
    pa1_override = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.040, rvol_normalized=4.0
    )
    assert pa1_override is not None and pa1_override.account == "ALPACA_PA1"
    coord.lanes["ALPACA_PA1"].breaker.tripped = False

    coord.lanes["ALPACA_PA1"]._account_entries_gated = True
    fb1 = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.040, rvol_normalized=4.0
    )
    assert fb1 is not None and fb1.account == "ALPACA_PA2"

    coord.lanes["ALPACA_PA2"]._account_entries_gated = True
    fb2 = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.040, rvol_normalized=4.0
    )
    assert fb2 is not None and fb2.account == "ALPACA_PA3"

    coord.lanes["ALPACA_PA3"]._account_entries_gated = True
    assert (
        select_situation_lane(
            coord.lanes, origin="INVERSE_HEDGE_SQQQ", natr_pct=0.020, rvol_normalized=2.0
        )
        is None
    )

    # Reset account gates and check PA3 -> PA2 and PA2 -> PA3 fallback directions.
    for lane in coord.lanes.values():
        lane._account_entries_gated = False
    coord.lanes["ALPACA_PA3"]._account_entries_gated = True
    fb_inv = select_situation_lane(coord.lanes, origin="INVERSE_HEDGE_SOXS", natr_pct=0.012)
    assert fb_inv is not None and fb_inv.account == "ALPACA_PA2"
    coord.lanes["ALPACA_PA3"]._account_entries_gated = False
    coord.lanes["ALPACA_PA2"]._account_entries_gated = True
    fb_struct = select_situation_lane(
        coord.lanes, origin="TREND_ALIGNED_LONG", natr_pct=0.022, rvol_normalized=2.0
    )
    assert fb_struct is not None and fb_struct.account == "ALPACA_PA3"
    coord.lanes["ALPACA_PA2"]._account_entries_gated = False

    # 3. Coordinator dispatch_movers routes by situation & preserves CrossLaneSymbolLock.
    etb = {
        **MOVER_ADMISSION_EVIDENCE,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
    }
    routed = coord.dispatch_movers(
        [
            {
                "symbol": "NVDA",
                "last_price": 120.0,
                "natr_pct": 0.038,
                "rvol_normalized": 4.2,
                **etb,
            },
            {
                "symbol": "AMD",
                "last_price": 140.0,
                "natr_pct": 0.022,
                "rvol_normalized": 2.0,
                **etb,
            },
            {
                "symbol": "MSFT",
                "last_price": 410.0,
                "natr_pct": 0.012,
                "rvol_normalized": 1.8,
                **etb,
            },
            {
                "symbol": "NVDA",
                "last_price": 120.0,
                "natr_pct": 0.038,
                "rvol_normalized": 4.2,
                **etb,
            },
        ],
        macro_regime=1,
        session="RTH",
    )
    assert {(r["symbol"], r["account"]) for r in routed} == {
        ("NVDA", "ALPACA_PA1"),
        ("AMD", "ALPACA_PA2"),
        ("MSFT", "ALPACA_PA3"),
    }

    # 4. Execution worker with PA1's request budget used up. Item 835: the account refresh that
    # a new scan generation and an admission need is made on every lane or on none, and only
    # while each lane keeps read room. A lane without room therefore defers them on every lane:
    # nothing is admitted on PA2 or PA3 either, where before Item 835 the entry fell back from
    # PA1 to PA2. The deferral is counted on the lane that was short, and the healthy lanes are
    # not gated (no farm-wide R9 account gating).
    from tier0_sota import risk as rk

    exec_dir = tmp_path / "exec_route"
    exec_dir.mkdir()
    stop = threading.Event()

    class _RoutedBroker(_FakeTradingClient):
        def __init__(self, equity: str) -> None:
            super().__init__()
            self.identity = uuid4()
            self.equity = equity

        def get_account(self):
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity=self.equity,
                last_equity="100000",
            )

        def get_all_positions(self):
            return []

        def get_orders(self, request):
            return []

        def get_clock(self):
            return SimpleNamespace(is_open=True)

        def get_asset(self, symbol):
            return SimpleNamespace(tradable=True, attributes=[])

        def get_order_by_id(self, order_id, *args):
            request = self.orders[0]
            assert isinstance(request, LimitOrderRequest) and request.stop_loss is not None
            child = SimpleNamespace(
                id="child",
                status=SimpleNamespace(value="held"),
                replaced_by=None,
                symbol=request.symbol,
                side=SimpleNamespace(value="sell"),
                stop_price=str(request.stop_loss.stop_price),
            )
            return SimpleNamespace(
                id=order_id,
                legs=[child],
                status=SimpleNamespace(value="new"),
                filled_qty="0",
                filled_avg_price=None,
            )

    # PA1 at a -2% K2 drawdown (PAPER record-only) with a request budget of one a minute;
    # PA2 & PA3 healthy.
    brokers = {
        "ALPACA_PA1": _RoutedBroker("98000"),
        "ALPACA_PA2": _RoutedBroker("100000"),
        "ALPACA_PA3": _RoutedBroker("100000"),
    }
    farm = PaperFarmCoordinator(exec_dir, alpaca_clients=brokers)
    farm.lanes["ALPACA_PA1"].rate_budget = rk.ProtectiveExitRateBudget(1)

    # Pin to 10:00 ET RTH so refresh_accounts evaluates the settled daily fuse rather than the
    # 00:00-04:00 ET pre-settlement interim baseline window.
    rth_now = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)

    class _ClockMeta(type):
        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, datetime)

    class _RthClock(datetime, metaclass=_ClockMeta):
        @classmethod
        def now(cls, tz: Any = None) -> _RthClock:
            return cls.fromtimestamp(rth_now.timestamp(), tz)

    class _Quotes:
        def get_stock_latest_quote(self, request):
            return {"SMCI": SimpleNamespace(bid_price=50.00, ask_price=50.02, timestamp=rth_now)}

    smci_subscribed = threading.Event()

    class _Stream:
        def __init__(self, *args, feed) -> None:
            self.feed = feed

        def subscribe_trades(self, callback, *symbols) -> None:
            self.callback = callback
            if "SMCI" in symbols:
                smci_subscribed.set()

        def run(self) -> None:
            try:
                # Item 835: with PA1 short of read room the scan's rebuild is deferred and no
                # candidate is armed, so SMCI is never subscribed. Wait for the deferral to be
                # counted, then send the print all the same: it must reach no admission.
                deadline = time.monotonic() + 15
                pa1 = farm.lanes["ALPACA_PA1"]
                while not pa1.counters.get("rebuild_deferred_total"):
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                callback = getattr(self, "callback", None)
                if self.feed.value == "sip" and callback is not None:
                    asyncio.run(
                        callback(SimpleNamespace(symbol="SMCI", price=50.01, timestamp=rth_now))
                    )
            finally:
                stop.set()

        def stop(self) -> None:
            stop.set()

    now = rth_now.isoformat()
    (exec_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": False,
                "liquid_ge10_tca_rows": 85,
                "liquid_ge10_within_2x_envelope": True,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )
    (exec_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "SMCI",
                        **MOVER_ADMISSION_EVIDENCE,
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "RTH",
                        "bar_close_utc": now,
                        "natr_pct": 0.036,
                        "rvol_normalized": 4.5,
                        "last_price": 50.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", _Stream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=_Quotes())
    )
    monkeypatch.setattr(execution, "datetime", _RthClock)
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _: "RTH")
    execution.run_execution(exec_dir, stop=stop)
    assert farm.lanes["ALPACA_PA1"].breaker.tripped is True
    assert farm.lanes["ALPACA_PA1"].is_under_paper_breaker_override is True
    assert farm.lanes["ALPACA_PA2"]._account_entries_gated is False
    assert farm.lanes["ALPACA_PA3"]._account_entries_gated is False
    assert [len(brokers[acct].orders) for acct in sorted(brokers)] == [0, 0, 0]
    assert farm.lanes["ALPACA_PA1"].counters["rebuild_deferred_total"] >= 1
    # The candidate of the deferred scan was never armed, so its symbol was never subscribed.
    assert not smci_subscribed.is_set()
    for acct in ("ALPACA_PA2", "ALPACA_PA3"):
        assert "rebuild_deferred_total" not in farm.lanes[acct].counters
        assert "admission_refresh_deferred_total" not in farm.lanes[acct].counters


def test_guard_flatten_first_regime_flip_and_auto_reverse(tmp_path: Path) -> None:
    class _FlattenBroker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.canceled: list[str] = []
            self.child_status = "new"

        def get_order_by_id(self, order_id, *args):
            child = SimpleNamespace(
                id="child-oto",
                status=SimpleNamespace(value=self.child_status),
                replaced_by=None,
                symbol="NVDA",
                side=SimpleNamespace(value="sell"),
                stop_price="98.50",
                filled_qty="0",
            )
            return SimpleNamespace(
                id=order_id,
                legs=[child],
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="100.00",
            )

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled.append(order_id)
            if order_id == "child-oto":
                self.child_status = "canceled"

        def get_order_by_client_id(self, client_order_id: str):
            raise APIError(
                "missing", http_error=SimpleNamespace(response=SimpleNamespace(status_code=404))
            )

        def get_open_position(self, symbol: str):
            return SimpleNamespace(symbol=symbol, qty="10", qty_available="10")

    broker = _FlattenBroker()
    lane = AlpacaPaperLane("ALPACA_PA1", tmp_path, broker, CrossLaneSymbolLock())
    entry = lane.submit_guarded_entry(
        symbol="NVDA", side="LONG", ref_price=Decimal("100.00"), client_order_id="rev-parent"
    )
    assert entry is not None
    child = SimpleNamespace(
        id="child-oto",
        stop_price="98.50",
        status=SimpleNamespace(value="new"),
        replaced_by=None,
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        filled_qty="0",
    )
    parent = SimpleNamespace(
        id=entry["broker_order_id"],
        status=SimpleNamespace(value="filled"),
        filled_qty="10",
        filled_avg_price="100.00",
        legs=[child],
    )
    guard = Guard(
        lane,
        "rev-parent",
        "NVDA",
        "LONG",
        Decimal("98.50"),
        Decimal("98.50"),
        Decimal("0.015"),
        "RTH",
        False,
        parent,
        child,
    )

    # Regime/scan flip detector: BULL keeps LONG, CRASH/peak flips LONG, BULL flips SOXS/SHORT.
    assert not execution.guard_should_flatten_for_flip(
        guard, market_regime=1, rows={}, session="RTH"
    )
    assert execution.guard_should_flatten_for_flip(guard, market_regime=-1, rows={}, session="RTH")
    assert execution.guard_should_flatten_for_flip(
        guard,
        market_regime=0,
        rows={
            "NVDA": {
                "symbol": "NVDA",
                "extreme_mover_eligible": True,
                "session": "OVERNIGHT",
                "peak_confirmed": True,
            }
        },
        session="OVERNIGHT",
    )
    soxs_guard = Guard(
        lane,
        "soxs-parent",
        "SOXS",
        "LONG",
        Decimal("20.00"),
        Decimal("20.00"),
        Decimal("0.015"),
        "OVERNIGHT",
        False,
        parent,
    )
    assert not execution.guard_should_flatten_for_flip(
        soxs_guard, market_regime=-1, rows={}, session="OVERNIGHT"
    )
    assert execution.guard_should_flatten_for_flip(
        soxs_guard, market_regime=1, rows={}, session="OVERNIGHT"
    )

    # Flatten-first in RTH: tick 1 cancels resting OTO child; tick 2 submits MarketOrderRequest
    # (zero 5bp collared-limit repeg chase in RTH; off-hours uses collared extended-hours Limit).
    guard.reverse_flatten = True
    guard.on_price(Decimal("101.00"), "RTH")
    assert guard.triggered is True
    assert broker.canceled == ["child-oto"]
    assert len(broker.orders) == 1  # only the original entry so far

    guard.last_exit_check = 0
    guard.on_price(Decimal("101.00"), "RTH")
    assert len(broker.orders) == 2
    exit_ord = broker.orders[-1]
    assert isinstance(exit_ord, MarketOrderRequest)
    assert exit_ord.client_order_id == f"exit-{entry['broker_order_id']}"
    assert exit_ord.qty == 10.0
    assert lane.counters["reverses"] == 1


def _make_ts_bar(ts: datetime, open_px: float, close_px: float, vol: float) -> SimpleNamespace:
    return SimpleNamespace(
        timestamp=ts,
        open=open_px,
        high=max(open_px, close_px) * 1.002,
        low=min(open_px, close_px) * 0.998,
        close=close_px,
        volume=vol,
    )


@pytest.mark.usefixtures("last_closes_in_time")
def test_scanner_same_session_overnight_rvol_without_rth_dilution(tmp_path: Path) -> None:
    from datetime import timedelta

    # 2026-10-15 20:30 ET == 2026-10-16 00:30 UTC (EDT = UTC-4, OVERNIGHT session).
    now_utc = datetime(2026, 10, 16, 0, 30, tzinfo=UTC)
    ah_end = datetime(2026, 10, 15, 23, 55, tzinfo=UTC)  # 19:55 ET AFTER_HOURS
    on_start = datetime(2026, 10, 16, 0, 10, tzinfo=UTC)  # 20:10 ET OVERNIGHT

    # Heavy prior RTH/AH bars (500k vol) would crush RVOL to ~0.01 if mixed with BOATS bars.
    ah_heavy = [
        _make_ts_bar(ah_end - timedelta(minutes=10 - i), 52.0, 52.20, 500_000.0) for i in range(10)
    ]
    # 20 same-session OVERNIGHT bars: 15 quiet (1k vol) + 5 surging (3k vol) -> rvol = 3.0.
    soxs_on = [
        _make_ts_bar(
            on_start + timedelta(minutes=i),
            52.20 + i * 0.25,
            52.45 + i * 0.25,
            3_000.0 if i >= 15 else 1_000.0,
        )
        for i in range(20)
    ]
    # Early-session (< 6 same-session bars): 3 OVERNIGHT bars (1k, 1k -> 3k) -> rvol = 3.0.
    sqqq_on = [
        _make_ts_bar(now_utc - timedelta(minutes=3), 18.0, 18.30, 1_000.0),
        _make_ts_bar(now_utc - timedelta(minutes=2), 18.30, 18.60, 1_000.0),
        _make_ts_bar(now_utc - timedelta(minutes=1), 18.60, 19.00, 3_000.0),
    ]
    # Single opening OVERNIGHT bar (0 prior same-session bars): clean early fallback = 1.5.
    tqqq_on = [_make_ts_bar(now_utc - timedelta(minutes=1), 70.0, 74.0, 2_000.0)]

    class _OvernightBarsData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(req, "2026-10-15", {"SOXS": 52.2, "SQQQ": 52.2, "TQQQ": 70})

        def get_stock_bars(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "SOXS": [*ah_heavy, *soxs_on],
                    "SQQQ": [*ah_heavy[:2], *sqqq_on],
                    "TQQQ": [*ah_heavy[:2], *tqqq_on],
                }
            )

    scanner = ExtremeMoverScanner(
        screener_client=None,
        data_client=_OvernightBarsData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
    )
    doc = scanner.scan(top_k=10, now_utc=now_utc)
    by_sym = {e["symbol"]: e for e in doc["entries"]}

    assert by_sym["SOXS"]["session"] == "OVERNIGHT"
    assert by_sym["SOXS"]["rvol_normalized"] == pytest.approx(3.0)
    assert by_sym["SOXS"]["extreme_mover_eligible"] is True
    assert by_sym["SOXS"]["prior_close"] == pytest.approx(52.20)
    assert by_sym["SOXS"]["annual_borrow_rate"] == pytest.approx(
        INVERSE_ETF_ANNUAL_EXPENSE_RATES["SOXS"]
    )

    assert by_sym["SQQQ"]["rvol_normalized"] == pytest.approx(3.0)
    assert by_sym["SQQQ"]["annual_borrow_rate"] == pytest.approx(
        INVERSE_ETF_ANNUAL_EXPENSE_RATES["SQQQ"]
    )
    assert by_sym["SQQQ"]["prior_close"] == pytest.approx(52.20)

    assert by_sym["TQQQ"]["rvol_normalized"] == pytest.approx(1.5)
    assert by_sym["TQQQ"]["annual_borrow_rate"] == 0.0


@pytest.mark.usefixtures("last_closes_in_time")
def test_overnight_universe_seeding_discovers_boats_leaders() -> None:
    from datetime import timedelta

    # 2026-11-26 20:30 ET == 2026-11-27 01:30 UTC (EST = UTC-5, OVERNIGHT BOATS open).
    now_utc = datetime(2026, 11, 27, 1, 30, tzinfo=UTC)
    on_start = now_utc - timedelta(minutes=20)
    requested_symbols: list[str] = []

    class _EmptyScreener:
        def get_most_actives(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(most_actives=[])

        def get_market_movers(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _SeedData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(
                req,
                "2026-11-25",
                {"NVDA": 130, "META": 580, **dict.fromkeys(DEFAULT_PIN_SYMBOLS, 30)},
            )

        def get_stock_bars(self, req: object) -> SimpleNamespace:
            requested_symbols.extend(getattr(req, "symbol_or_symbols", ()))
            nvda_bars = [
                _make_ts_bar(
                    on_start + timedelta(minutes=i),
                    130.0 + i * 0.35,
                    130.35 + i * 0.35,
                    10_000.0 if i >= 15 else 2_500.0,
                )
                for i in range(20)
            ]
            meta_flat = [
                _make_ts_bar(on_start + timedelta(minutes=i), 580.0, 580.1, 100.0)
                for i in range(20)
            ]
            return SimpleNamespace(
                data={
                    "NVDA": nvda_bars,
                    "META": meta_flat,
                    **{
                        s: [_make_ts_bar(now_utc - timedelta(minutes=1), 30, 30, 100)]
                        for s in DEFAULT_PIN_SYMBOLS
                    },
                }
            )

    scanner = ExtremeMoverScanner(
        screener_client=_EmptyScreener(),
        data_client=_SeedData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
    )
    doc = scanner.scan(top_k=15, now_utc=now_utc)
    assert doc["feed_sources"] == ["alpaca_boats"]
    assert set(OVERNIGHT_SEED_SYMBOLS) <= set(requested_symbols)
    assert set(DEFAULT_PIN_SYMBOLS) <= set(requested_symbols)

    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert "NVDA" in by_sym
    assert by_sym["NVDA"]["extreme_mover_eligible"] is True
    assert "overnight_seed" in by_sym["NVDA"]["screen_buckets"]
    assert by_sym["NVDA"]["prior_close"] == pytest.approx(130.0)
    assert by_sym["NVDA"]["annual_borrow_rate"] == 0.0
    assert "META" not in by_sym
    assert set(DEFAULT_PIN_SYMBOLS) <= set(by_sym)


def test_inverse_hedge_soxs_sqqq_carries_prior_close_and_borrow_rate_through_execution(
    tmp_path: Path, monkeypatch
) -> None:
    # 1. Verify coordinator dispatch_movers admits INVERSE_HEDGE_SQQQ with scanner fields on PA3.
    coord = PaperFarmCoordinator(
        tmp_path / "coord", alpaca_clients={a: _FakeTradingClient() for a in ALPACA_LANE_PROFILES}
    )
    routed = coord.dispatch_movers(
        [
            {
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "SQQQ",
                "last_price": 22.50,
                "prior_close": 21.00,
                "annual_borrow_rate": INVERSE_ETF_ANNUAL_EXPENSE_RATES["SQQQ"],
                "natr_pct": 0.025,
                "extreme_mover_eligible": True,
                "overnight_tradable": True,
            }
        ],
        macro_regime=-1,
        session="OVERNIGHT",
    )
    assert len(routed) == 1
    assert routed[0]["symbol"] == "SQQQ"
    assert routed[0]["account"] == "ALPACA_PA3"

    # 2. Verify full execution.run_execution path preserves SOXS prior_close & annual_borrow_rate.
    fixed_now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    exec_dir = tmp_path / "exec_inv"
    exec_dir.mkdir()
    stop = threading.Event()

    class _OvernightBroker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.identity = uuid4()

        def get_account(self):
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self):
            return []

        def get_orders(self, request):
            return []

        def get_asset(self, symbol):
            return SimpleNamespace(tradable=True, attributes=["overnight_tradable"])

        def get_order_by_id(self, order_id, *args):
            return SimpleNamespace(
                id=order_id,
                legs=[],
                status=SimpleNamespace(value="new"),
                filled_qty="0",
                filled_avg_price=None,
            )

    brokers = {acct: _OvernightBroker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(exec_dir, alpaca_clients=brokers)

    class _Quotes:
        def get_stock_latest_quote(self, request):
            return {"SOXS": SimpleNamespace(bid_price=57.10, ask_price=57.18, timestamp=fixed_now)}

    class _Stream:
        def __init__(self, *args, feed) -> None:
            self.feed = feed
            self.subscribed = threading.Event()

        def subscribe_trades(self, callback, *symbols) -> None:
            self.callback = callback
            if "SOXS" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if self.feed.value == "boats":
                asyncio.run(
                    self.callback(SimpleNamespace(symbol="SOXS", price=57.15, timestamp=fixed_now))
                )
                stop.set()
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    now = fixed_now.isoformat()
    (exec_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {"regime": -1},
                "entries": [
                    {
                        "symbol": "SOXS",
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        **MOVER_ADMISSION_EVIDENCE,
                        "bar_close_utc": now,
                        "natr_pct": 0.024,
                        "rvol_normalized": 3.5,
                        "last_price": 57.15,
                        "prior_close": 52.20,
                        "annual_borrow_rate": INVERSE_ETF_ANNUAL_EXPENSE_RATES["SOXS"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", _Stream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=_Quotes())
    )
    _anchor_execution_clock(monkeypatch, fixed_now)
    execution.run_execution(exec_dir, stop=stop)

    assert len(brokers["ALPACA_PA3"].orders) == 1
    assert len(brokers["ALPACA_PA1"].orders) == 0
    assert len(brokers["ALPACA_PA2"].orders) == 0
    with duckdb.connect(str(farm.lanes["ALPACA_PA3"].duckdb_path), read_only=True) as db:
        row = db.execute(
            "SELECT origin, annual_rate, prior_close FROM paper_entry_decisions"
        ).fetchone()
    assert row == ("INVERSE_HEDGE_SOXS", Decimal("0.0099000000"), Decimal("52.200000"))


def test_scanner_unusual_volume_buildup_absorption_and_causal_peak_confirmed() -> None:
    from datetime import timedelta

    # 2026-10-15 11:00 ET == 2026-10-15 15:00 UTC (RTH).
    now_utc = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)
    start_ts = now_utc - timedelta(minutes=20)

    # 18 quiet base bars around $100 (low range, vol=100k), then bar 18 spikes to $106
    # (>= 2*NATR above ~$100 VWAP), then bar 19 closes red below prior low with ramping volume.
    peak_bars = [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=i),
            open=100.0,
            high=100.40,
            low=99.60,
            close=100.10,
            volume=100_000.0,
        )
        for i in range(17)
    ]
    peak_bars.extend(
        [
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=17),
                open=101.0,
                high=103.0,
                low=100.8,
                close=102.8,
                volume=220_000.0,
            ),
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=18),
                open=102.8,
                high=107.0,
                low=104.5,
                close=106.5,
                volume=320_000.0,
            ),
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=19),
                open=106.2,
                high=106.4,
                low=103.5,
                close=103.8,
                volume=450_000.0,
            ),
        ]
    )

    # Absorption symbol: high RVOL + tight final bar range -> high hidden_volume_ratio, no peak.
    abs_bars = [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=i),
            open=50.0,
            high=50.8,
            low=49.2,
            close=50.2,
            volume=100_000.0,
        )
        for i in range(17)
    ]
    abs_bars.extend(
        [
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=17),
                open=51.0,
                high=51.8,
                low=50.8,
                close=51.6,
                volume=200_000.0,
            ),
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=18),
                open=51.6,
                high=52.2,
                low=51.5,
                close=52.1,
                volume=260_000.0,
            ),
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=19),
                open=52.1,
                high=52.25,
                low=52.05,
                close=52.20,
                volume=340_000.0,
            ),
        ]
    )

    class _UvScreener:
        def get_most_actives(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(most_actives=[])

        def get_market_movers(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[
                    SimpleNamespace(
                        symbol="SMCI", price=103.8, volume=5_000_000, percent_change=6.5
                    ),
                    SimpleNamespace(
                        symbol="NVDA", price=52.2, volume=5_000_000, percent_change=4.4
                    ),
                ],
                losers=[],
            )

    class _UvData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(req, "2026-10-14", {"SMCI": 100, "NVDA": 50})

        def get_stock_bars(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(data={"SMCI": peak_bars, "NVDA": abs_bars})

        def get_stock_trades(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "SMCI": [SimpleNamespace(symbol="SMCI", size=450, exchange="D")],
                    "NVDA": [
                        SimpleNamespace(symbol="NVDA", size=500, exchange="D"),
                        SimpleNamespace(symbol="NVDA", size=500, exchange="Q"),
                    ],
                }
            )

    scanner = ExtremeMoverScanner(
        screener_client=_UvScreener(),
        data_client=_UvData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
    )
    doc = scanner.scan(top_k=10, now_utc=now_utc)
    by_sym = {e["symbol"]: e for e in doc["entries"]}

    smci = by_sym["SMCI"]
    assert smci["vol_buildup_ratio"] >= 3.0
    assert smci["vol_ramp_bars"] == 3
    assert smci["unusual_volume_buildup"] is True
    assert smci["hidden_volume_ratio"] > 0.0
    assert smci["peak_confirmed"] is True

    nvda = by_sym["NVDA"]
    assert nvda["vol_buildup_ratio"] >= 2.5
    assert nvda["vol_ramp_bars"] == 3
    assert nvda["unusual_volume_buildup"] is True
    assert nvda["darkpool_trf_ratio"] == 0.5
    # Tight final bar range (0.20) vs ATR (~1.5) -> strong absorption proxy (> rvol).
    assert nvda["hidden_volume_ratio"] > nvda["rvol_normalized"]
    assert nvda["peak_confirmed"] is False


def test_live_lane_preset_bundle_roundtrip_with_runner_and_tv_tickets(tmp_path: Path) -> None:
    from tier0_sota.tv.tickets import refresh_tickets_from_paths

    assert runner_build_bundle is build_live_lane_preset_bundle
    now_utc = datetime(2026, 10, 15, 15, 0, 20, tzinfo=UTC)
    bar_close_iso = datetime(2026, 10, 15, 15, 0, 0, tzinfo=UTC).isoformat()

    scan_doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_utc.isoformat(),
        "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
        "macro_regime": {"regime": 1, "regime_label": "BULL"},
        "pin_symbols": list(DEFAULT_PIN_SYMBOLS),
        "ranked_count": 3,
        "entries": [
            {
                **MOVER_ADMISSION_EVIDENCE,
                "rank": 1,
                "symbol": "NVDA",
                "score": 48.0,
                "last_price": 135.0,
                "prior_close": 128.0,
                "annual_borrow_rate": 0.0,
                "session_move_pct": 5.47,
                "rvol_normalized": 3.8,
                "vol_buildup_ratio": 2.4,
                "vol_ramp_bars": 3,
                "unusual_volume_buildup": True,
                "hidden_volume_ratio": 4.2,
                "peak_confirmed": False,
                "dollar_vol": 25_000_000.0,
                "darkpool_trf_ratio": 0.44,
                "side": "BUY",
                "session": "RTH",
                "bar_close_utc": bar_close_iso,
                "trailing_schedule": "wide_natr_adaptive",
                "natr_pct": 0.035,
                "initial_stop_px": 132.30,
                "extreme_mover_eligible": True,
                "pinned": False,
                "shortable": True,
                "easy_to_borrow": True,
            },
            {
                **MOVER_ADMISSION_EVIDENCE,
                "rank": 2,
                "symbol": "AMD",
                "score": 32.0,
                "last_price": 150.0,
                "prior_close": 144.0,
                "annual_borrow_rate": 0.0,
                "session_move_pct": 4.17,
                "rvol_normalized": 1.9,
                "vol_buildup_ratio": 1.4,
                "vol_ramp_bars": 1,
                "unusual_volume_buildup": False,
                "hidden_volume_ratio": 1.2,
                "peak_confirmed": False,
                "dollar_vol": 15_000_000.0,
                "darkpool_trf_ratio": 0.22,
                "side": "BUY",
                "session": "RTH",
                "bar_close_utc": bar_close_iso,
                "trailing_schedule": "baseline",
                "natr_pct": 0.022,
                "initial_stop_px": 147.00,
                "extreme_mover_eligible": True,
                "pinned": False,
                "shortable": True,
                "easy_to_borrow": True,
            },
            {
                "rank": 3,
                "symbol": "SOXS",
                "score": 21.0,
                "last_price": 24.0,
                "prior_close": 24.2,
                "annual_borrow_rate": INVERSE_ETF_ANNUAL_EXPENSE_RATES["SOXS"],
                "session_move_pct": -0.83,
                "rvol_normalized": 0.7,
                "vol_buildup_ratio": 0.9,
                "vol_ramp_bars": 0,
                "unusual_volume_buildup": False,
                "hidden_volume_ratio": 0.5,
                "peak_confirmed": False,
                "dollar_vol": 2_000_000.0,
                "darkpool_trf_ratio": 0.15,
                "side": "BUY",
                "session": "RTH",
                "bar_close_utc": bar_close_iso,
                "trailing_schedule": "tight_near_lossless",
                "natr_pct": 0.012,
                "initial_stop_px": 23.64,
                "extreme_mover_eligible": False,
                "pinned": True,
                "shortable": False,
                "easy_to_borrow": False,
            },
        ],
    }

    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    bundle_path = tmp_path / "live_lane_order_preset_bundle.json"
    movers_path.write_text(scan_json(scan_doc), encoding="utf-8")

    bundle = build_live_lane_preset_bundle(scan_doc, output_path=bundle_path)
    assert bundle_path.is_file()
    assert bundle["schema_version"] == "tier0.live-lane-preset-bundle.v1"
    assert bundle["paper_only"] is True
    assert bundle["live_execution_enabled"] is False

    rows = {r["symbol"]: r for r in bundle["top_potential_symbols"]}
    assert rows["NVDA"]["lane_account"] == "ALPACA_PA1"
    assert rows["NVDA"]["lane_id"] == "L1_ORB_BURST"
    assert rows["NVDA"]["entry_eligible"] is True
    assert rows["NVDA"]["entry_hold_reason"] is None
    assert rows["NVDA"]["order_mode"] == "STOP_MARKET"
    assert rows["NVDA"]["unusual_volume_buildup"] is True
    assert rows["NVDA"]["darkpool_trf_ratio"] == 0.44

    assert rows["AMD"]["lane_account"] == "ALPACA_PA2"
    assert rows["AMD"]["lane_id"] == "L2_STRUCTURAL_TREND"
    assert rows["AMD"]["entry_eligible"] is True

    assert rows["SOXS"]["lane_account"] == "ALPACA_PA3"
    assert rows["SOXS"]["entry_eligible"] is False
    assert rows["SOXS"]["entry_hold_reason"] == "LOW_MOVE_NOT_EXTREME"

    # Fail-closed when TCA calibration blocks new entries.
    held = build_live_lane_preset_bundle(scan_doc, tca_allows_entry=False)
    assert all(
        r["entry_eligible"] is False and r["entry_hold_reason"] == "TCA_RECALIBRATION_REQUIRED"
        for r in held["top_potential_symbols"]
    )

    # Round-trip into TV Half-Auto tickets confirms READY_HALF_AUTO wiring.
    tv_doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        bundle_path=bundle_path,
        out_dir=tmp_path / "tv_sota_pack",
        venue="ALPACA",
        now_utc=now_utc,
    )
    tv_by_sym = {t["symbol"]: t for t in tv_doc["tickets"]}
    assert tv_by_sym["NVDA"]["action_gate"] == "READY_HALF_AUTO"
    assert tv_by_sym["AMD"]["action_gate"] == "READY_HALF_AUTO"
    assert "SOXS" not in tv_by_sym


def test_runner_resolve_pin_symbols_upgrades_legacy_two_pin_override() -> None:
    assert _resolve_pin_symbols("SOXL,SOXS") == DEFAULT_PIN_SYMBOLS
    assert _resolve_pin_symbols(" soxs , soxl ") == DEFAULT_PIN_SYMBOLS
    assert _resolve_pin_symbols("") == DEFAULT_PIN_SYMBOLS
    assert _resolve_pin_symbols(" , ") == DEFAULT_PIN_SYMBOLS
    assert _resolve_pin_symbols("SOXL,SOXS,TQQQ,SQQQ") == DEFAULT_PIN_SYMBOLS
    assert _resolve_pin_symbols("nvda, amd, NVDA") == ("NVDA", "AMD")
    assert _resolve_pin_symbols("SOXL,NVDA") == ("SOXL", "NVDA")


def _stage_sample_tv_preset(
    manifest_dir: Path,
    *,
    staged_at: datetime,
    symbol: str,
    side: str,
    session: str,
    trigger_price: float,
    stop_price: float,
    natr_pct: float,
    trailing_schedule: str,
    order_type: str,
    limit_collar_bps: float,
    rvol: float | None = None,
    venue: str = "ALPACA",
    venue_profile: str | None = None,
    shortable: bool | None = None,
    easy_to_borrow: bool | None = None,
) -> dict[str, object]:
    from tier0_sota.tv.bridge import stage_tv_alert_preset

    payload: dict[str, object] = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": symbol,
        "ts_utc_ms": 1795746660000,
        "bar_confirmed": True,
        "side": side,
        "qty": 1,
        "venue": venue,
        "session": session,
        "order_type": order_type,
        "trigger_price": trigger_price,
        "stop_price": stop_price,
        "limit_collar_bps": limit_collar_bps,
        "trailing_schedule": trailing_schedule,
        "natr_pct": natr_pct,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "data_source": "alpaca_boats" if session == "OVERNIGHT" else "alpaca_sip",
    }
    if venue_profile is not None:
        payload["venue_profile"] = venue_profile
    if rvol is not None:
        payload["rvol"] = rvol
    if shortable is not None:
        payload["shortable"] = shortable
    if easy_to_borrow is not None:
        payload["easy_to_borrow"] = easy_to_borrow
    return stage_tv_alert_preset(
        payload,
        now_utc=staged_at,
        origin=PresetOrigin.SCAN,
        staged_path=manifest_dir / "tv_sota_pack" / "staged_tv_presets.json",
        watchlist_path=manifest_dir / "missing_wl.json",
        venue=venue,
        expected_source="alpaca_boats" if session == "OVERNIGHT" else "alpaca_sip",
        live_intake=False,
    )


class _TvConfirmBroker(_FakeTradingClient):
    def __init__(self, *, positions: list[SimpleNamespace] | None = None) -> None:
        super().__init__(shortable=True, etb=True)
        self.identity = uuid4()
        self.positions = positions or []

    def get_account(self) -> SimpleNamespace:
        return SimpleNamespace(
            id=self.identity,
            status=SimpleNamespace(value="ACTIVE"),
            account_blocked=False,
            trading_blocked=False,
            trade_suspended_by_user=False,
            equity="100000",
            last_equity="100000",
        )

    def get_all_positions(self) -> list[SimpleNamespace]:
        return list(self.positions)

    def get_orders(self, _req: object) -> list[SimpleNamespace]:
        return []

    def get_clock(self) -> SimpleNamespace:
        return SimpleNamespace(is_open=True)

    def get_asset(self, symbol: str) -> SimpleNamespace:
        return SimpleNamespace(
            symbol=symbol,
            tradable=True,
            shortable=self.shortable,
            easy_to_borrow=self.etb,
            attributes=["overnight_tradable"],
        )

    def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
        for idx, req in enumerate(self.orders, 1):
            if getattr(req, "client_order_id", None) == cid:
                legs = []
                sl = getattr(req, "stop_loss", None)
                if sl is not None:
                    legs.append(
                        SimpleNamespace(
                            id=f"child-{idx}",
                            status=SimpleNamespace(value="held"),
                            replaced_by=None,
                            symbol=getattr(req, "symbol", ""),
                            side=SimpleNamespace(value="sell"),
                            stop_price=str(sl.stop_price),
                        )
                    )
                return SimpleNamespace(
                    id=f"ord-{idx}",
                    legs=legs,
                    status=SimpleNamespace(value="new"),
                    filled_qty="0",
                    filled_avg_price=None,
                    submitted_at=datetime.now(UTC),
                )
        raise APIError(
            "missing", http_error=SimpleNamespace(response=SimpleNamespace(status_code=404))
        )

    def get_order_by_id(self, order_id: str, *args: object) -> SimpleNamespace:
        idx = int(order_id.removeprefix("ord-")) - 1
        req = self.orders[idx]
        return self.get_order_by_client_id(str(getattr(req, "client_order_id", "")))


def test_confirmed_tv_preset_paper_multi_situation_24x5_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _setup_env(
        base_dir: Path,
        *,
        quote_map: dict[str, tuple[float, float]],
        now_dt: datetime,
        positions_by_acct: dict[str, list[SimpleNamespace]] | None = None,
    ) -> tuple[PaperFarmCoordinator, dict[str, _TvConfirmBroker]]:
        brokers = {
            acct: _TvConfirmBroker(positions=(positions_by_acct or {}).get(acct))
            for acct in ALPACA_LANE_PROFILES
        }
        farm = PaperFarmCoordinator(base_dir, alpaca_clients=brokers)

        class _LiveQuotes:
            def get_stock_latest_quote(self, req: object) -> dict[str, SimpleNamespace]:
                sym = str(getattr(req, "symbol_or_symbols", ""))
                bid_px, ask_px = quote_map[sym]
                return {sym: SimpleNamespace(bid_price=bid_px, ask_price=ask_px, timestamp=now_dt)}

        monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
        monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: farm)
        monkeypatch.setattr(
            execution.ExtremeMoverScanner,
            "from_env",
            lambda *_a, **_kw: SimpleNamespace(data_client=_LiveQuotes()),
        )
        return farm, brokers

    # (1) RTH OTO STOP_MARKET + progressive 4-tier R-lock + Guard adoption -> PA1 (L1_ORB_BURST).
    rth_dir = tmp_path / "rth"
    rth_now = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)  # 11:00 ET RTH
    nvda_staged = _stage_sample_tv_preset(
        rth_dir,
        staged_at=rth_now,
        symbol="NVDA",
        side="BUY",
        session="RTH",
        trigger_price=100.0,
        stop_price=98.10,
        natr_pct=0.035,
        trailing_schedule="wide_natr_adaptive",
        order_type="STOP_MARKET",
        limit_collar_bps=0.0,
        rvol=4.2,
    )
    rth_farm, rth_brokers = _setup_env(
        rth_dir, quote_map={"NVDA": (100.00, 100.02)}, now_dt=rth_now
    )
    (rth_dir / "compounding_feedback_policy_manifest.json").write_text("{", encoding="utf-8")
    rth_receipt = execution.submit_confirmed_tv_preset_paper(
        rth_dir, alert_id=str(nvda_staged["alert_id"]), qty=2, dry_run=False, now_utc=rth_now
    )
    observation = rth_receipt["compounding_feedback_policy_observation"]
    assert observation["file_state"] == "CORRUPT"
    assert observation["verdict"]["would_block"] is True
    assert observation["effect"]["admitted"] is True
    assert rth_receipt["ok"] is True
    assert rth_receipt["dry_run"] is False
    assert rth_receipt["submitted"] is True
    assert rth_receipt["paper_only"] is True
    assert rth_receipt["live_execution_enabled"] is False
    assert rth_receipt["lane_account"] == "ALPACA_PA1"
    assert rth_receipt["session"] == "RTH"
    assert rth_receipt["order_type"] == "STOP_MARKET"
    assert rth_receipt["protective_stop_mode"] == "NATIVE_OTO_STOP"
    rl = rth_receipt["r_lock_levels"]
    assert (
        rth_receipt["stop_price"]
        < rth_receipt["entry_limit"]
        < rl["be_plus_fee"]
        < rl["lock_at_1r"]
        < rl["lock_at_2r"]
        < rl["lock_at_3r"]
    )
    assert len(rth_brokers["ALPACA_PA1"].orders) == 1
    oto_req = rth_brokers["ALPACA_PA1"].orders[0]
    assert isinstance(oto_req, LimitOrderRequest)
    assert oto_req.order_class == OrderClass.OTO
    assert oto_req.stop_loss is not None and oto_req.qty == 2
    assert oto_req.extended_hours is False
    # Staged JSON must NEVER be mutated to semi_auto_confirmed=True.
    staged_doc = json.loads(
        (rth_dir / "tv_sota_pack" / "staged_tv_presets.json").read_text(encoding="utf-8")
    )
    assert staged_doc["semi_auto_confirmed"] is False
    assert all(p["semi_auto_confirmed"] is False for p in staged_doc["presets"])
    # Execution supervisor immediately adopts the handed-off guard from DuckDB.
    adopted = execution.restore_guards(rth_farm, {a: {} for a in ALPACA_LANE_PROFILES})
    assert "NVDA" in adopted and adopted["NVDA"].client_id == rth_receipt["client_order_id"]

    # (2) PRE_MARKET & AFTER_HOURS 35bp STOP_LIMIT supervised exit -> PA2 (L2_STRUCTURAL_TREND).
    for label, ext_now, sess_name in (
        ("pre", datetime(2026, 10, 15, 12, 30, tzinfo=UTC), "PRE_MARKET"),  # 08:30 ET
        ("ah", datetime(2026, 10, 15, 21, 30, tzinfo=UTC), "AFTER_HOURS"),  # 17:30 ET
    ):
        ext_dir = tmp_path / label
        amd_staged = _stage_sample_tv_preset(
            ext_dir,
            staged_at=ext_now,
            symbol="AMD",
            side="BUY",
            session=sess_name,
            trigger_price=150.0,
            stop_price=147.75,
            natr_pct=0.022,
            trailing_schedule="baseline",
            order_type="STOP_LIMIT",
            limit_collar_bps=35.0,
            rvol=2.0,
        )
        ext_farm, ext_brokers = _setup_env(
            ext_dir, quote_map={"AMD": (150.00, 150.10)}, now_dt=ext_now
        )
        ext_res = execution.submit_confirmed_tv_preset_paper(
            ext_dir, alert_id=str(amd_staged["alert_id"]), qty=1, dry_run=False, now_utc=ext_now
        )
        assert ext_res["lane_account"] == "ALPACA_PA2"
        assert ext_res["session"] == sess_name
        assert ext_res["order_type"] == "STOP_LIMIT"
        assert ext_res["collar_bps"] == 35.0
        assert ext_res["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
        assert ext_res["stop_limit_price"] < ext_res["stop_price"] < ext_res["entry_limit"]
        ext_req = ext_brokers["ALPACA_PA2"].orders[0]
        assert isinstance(ext_req, LimitOrderRequest)
        assert ext_req.extended_hours is True and ext_req.order_class is None
        with duckdb.connect(str(ext_farm.lanes["ALPACA_PA2"].duckdb_path), read_only=True) as db:
            sup_n = db.execute("SELECT COUNT(*) FROM paper_supervised_stops").fetchone()
        assert sup_n == (1,)

    # (3) OVERNIGHT inverse hedge (SOXS -> PA3 50bp <= 1.00% even with wide NATR/high RVOL).
    on_dir = tmp_path / "overnight"
    on_now = datetime(2026, 11, 27, 2, 30, tzinfo=UTC)  # 21:30 ET OVERNIGHT
    soxs_staged = _stage_sample_tv_preset(
        on_dir,
        staged_at=on_now,
        symbol="SOXS",
        side="BUY",
        session="OVERNIGHT",
        trigger_price=55.0,
        stop_price=54.45,
        natr_pct=0.035,
        trailing_schedule="wide_natr_adaptive",
        order_type="STOP_LIMIT",
        limit_collar_bps=50.0,
        rvol=4.5,
    )
    on_farm, on_brokers = _setup_env(on_dir, quote_map={"SOXS": (55.00, 55.08)}, now_dt=on_now)
    on_res = execution.submit_confirmed_tv_preset_paper(
        on_dir, alert_id=str(soxs_staged["alert_id"]), qty=1, dry_run=False, now_utc=on_now
    )
    assert on_res["lane_account"] == "ALPACA_PA3"
    assert on_res["origin"] == "INVERSE_HEDGE_SOXS"
    assert on_res["session"] == "OVERNIGHT"
    assert on_res["order_type"] == "STOP_LIMIT"
    assert on_res["collar_bps"] == 50.0
    loss_frac = (
        Decimal(str(on_res["entry_limit"])) - Decimal(str(on_res["stop_price"]))
    ) / Decimal(str(on_res["entry_limit"]))
    assert Decimal("0") < loss_frac <= Decimal("0.0100")
    assert len(on_brokers["ALPACA_PA3"].orders) == 1
    with duckdb.connect(str(on_farm.lanes["ALPACA_PA3"].duckdb_path), read_only=True) as db:
        row = db.execute(
            "SELECT origin, annual_rate, prior_close FROM paper_entry_decisions"
        ).fetchone()
    assert row == ("INVERSE_HEDGE_SOXS", Decimal("0.0099000000"), Decimal("55.000000"))

    # (4) OVERNIGHT Alpaca SELL fail-closed refusal + CLOSED session refusal.
    sell_dir = tmp_path / "overnight_sell"
    sell_staged = _stage_sample_tv_preset(
        sell_dir,
        staged_at=on_now,
        symbol="SMCI",
        side="SELL",
        session="OVERNIGHT",
        trigger_price=40.0,
        stop_price=40.40,
        natr_pct=0.015,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_LIMIT",
        limit_collar_bps=50.0,
        venue="IBKR",
        shortable=True,
        easy_to_borrow=True,
    )
    _, sell_brokers = _setup_env(sell_dir, quote_map={"SMCI": (39.95, 40.05)}, now_dt=on_now)
    with pytest.raises(ValueError, match="ROUTE_IBKR_OR_INVERSE_HEDGE_SOXS_SQQQ"):
        execution.submit_confirmed_tv_preset_paper(
            sell_dir, alert_id=str(sell_staged["alert_id"]), now_utc=on_now
        )
    assert all(len(b.orders) == 0 for b in sell_brokers.values())
    closed_now = datetime(2026, 11, 27, 0, 59, tzinfo=UTC)  # 19:59 ET Thanksgiving CLOSED
    with pytest.raises(ValueError, match="CLOSED"):
        execution.submit_confirmed_tv_preset_paper(
            on_dir, alert_id=str(soxs_staged["alert_id"]), now_utc=closed_now
        )

    # (5) CrossLaneSymbolLock overlap refusal when symbol already held on another lane.
    lock_dir = tmp_path / "lock_conflict"
    lock_staged = _stage_sample_tv_preset(
        lock_dir,
        staged_at=rth_now,
        symbol="NVDA",
        side="BUY",
        session="RTH",
        trigger_price=100.0,
        stop_price=98.10,
        natr_pct=0.035,
        trailing_schedule="wide_natr_adaptive",
        order_type="STOP_MARKET",
        limit_collar_bps=0.0,
        rvol=4.0,
    )
    _, lock_brokers = _setup_env(
        lock_dir,
        quote_map={"NVDA": (100.00, 100.02)},
        now_dt=rth_now,
        positions_by_acct={"ALPACA_PA2": [SimpleNamespace(symbol="NVDA", qty="5")]},
    )
    with pytest.raises(PermissionError, match="CrossLaneSymbolLock"):
        execution.submit_confirmed_tv_preset_paper(
            lock_dir, alert_id=str(lock_staged["alert_id"]), now_utc=rth_now
        )
    assert all(len(b.orders) == 0 for b in lock_brokers.values())

    # (6) dry_run=True zero-submit & zero-DuckDB-write proof (SQQQ -> PA3).
    dry_dir = tmp_path / "dry_run"
    sqqq_staged = _stage_sample_tv_preset(
        dry_dir,
        staged_at=on_now,
        symbol="SQQQ",
        side="BUY",
        session="OVERNIGHT",
        trigger_price=46.50,
        stop_price=46.04,
        natr_pct=0.002,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_LIMIT",
        limit_collar_bps=50.0,
    )
    _, dry_brokers = _setup_env(dry_dir, quote_map={"SQQQ": (46.48, 46.52)}, now_dt=on_now)
    preview = execution.submit_confirmed_tv_preset_paper(
        dry_dir, alert_id=str(sqqq_staged["alert_id"]), qty=1, dry_run=True, now_utc=on_now
    )
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["would_submit"] is True
    assert preview["paper_only"] is True
    assert preview["live_execution_enabled"] is False
    assert preview["lane_account"] == "ALPACA_PA3"
    assert preview["collar_bps"] == 50.0
    assert all(len(b.orders) == 0 for b in dry_brokers.values())
    assert list(dry_dir.glob("*.duckdb")) == []

    # (7) LIVE_EXECUTION_ENABLED=true / api.alpaca.markets hard refusal even with dormant live key.
    from tier0_sota.live.runner import verify_paper_environment as real_verify

    monkeypatch.setattr(execution, "verify_paper_environment", real_verify)
    paper_env = {
        "ALPACA_PAPER": "true",
        "LIVE_EXECUTION_ENABLED": "false",
        "IBKR_HOST": "127.0.0.1",
        "IBKR_PORT": "4002",
        "APCA_API_BASE_URL": PAPER_ALPACA_ENDPOINT,
        "ALPACA_PA1_API_KEY": "PKTEST1",
        "ALPACA_PA1_SECRET": "sec1",
        "ALPACA_PA2_API_KEY": "PKTEST2",
        "ALPACA_PA2_SECRET": "sec2",
        "ALPACA_PA3_API_KEY": "PKTEST3",
        "ALPACA_PA3_SECRET": "sec3",
        "ALPACA_LIVE_API_KEY": "AK_DORMANT_ISOLATED",
    }
    for k, v in paper_env.items():
        monkeypatch.setenv(k, v)
    # A live key name in a paper process is refused, dormant or not, while every paper guard
    # holds; with the name gone the same strict paper dry-run passes.
    with pytest.raises(PermissionError, match="live key name"):
        execution.submit_confirmed_tv_preset_paper(
            dry_dir, alert_id=str(sqqq_staged["alert_id"]), qty=1, dry_run=True, now_utc=on_now
        )
    monkeypatch.delenv("ALPACA_LIVE_API_KEY")
    ok_preview = execution.submit_confirmed_tv_preset_paper(
        dry_dir, alert_id=str(sqqq_staged["alert_id"]), qty=1, dry_run=True, now_utc=on_now
    )
    assert ok_preview["ok"] is True and ok_preview["live_execution_enabled"] is False

    for bad_key, bad_val in (
        ("LIVE_EXECUTION_ENABLED", "true"),
        ("APCA_API_BASE_URL", "https://api.alpaca.markets"),
        ("ALPACA_PAPER", "false"),
    ):
        monkeypatch.setenv(bad_key, bad_val)
        with pytest.raises(PermissionError):
            execution.submit_confirmed_tv_preset_paper(
                dry_dir, alert_id=str(sqqq_staged["alert_id"]), qty=1, dry_run=True, now_utc=on_now
            )
        monkeypatch.setenv(bad_key, paper_env[bad_key])


def test_confirmed_tv_preset_quote_freshness_uses_post_fetch_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta

    t0 = datetime(2026, 11, 27, 2, 30, 0, tzinfo=UTC)
    staged = _stage_sample_tv_preset(
        tmp_path,
        staged_at=t0,
        symbol="SQQQ",
        side="BUY",
        session="OVERNIGHT",
        trigger_price=46.50,
        stop_price=46.04,
        natr_pct=0.002,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_LIMIT",
        limit_collar_bps=50.0,
    )
    brokers = {acct: _TvConfirmBroker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)

    clock_state = {"now": t0}

    class _AdvancingDatetime:
        @staticmethod
        def now(tz: object = None) -> datetime:
            return clock_state["now"]

    quote_ts = {"ts": t0 + timedelta(seconds=1, milliseconds=500)}

    class _TickingQuotes:
        def get_stock_latest_quote(self, _req: object) -> dict[str, SimpleNamespace]:
            # Advance wall clock +2s (simulating refresh_accounts + quote HTTP RTT).
            clock_state["now"] = t0 + timedelta(seconds=2)
            return {
                "SQQQ": SimpleNamespace(bid_price=46.48, ask_price=46.52, timestamp=quote_ts["ts"])
            }

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: farm)
    monkeypatch.setattr(execution, "datetime", _AdvancingDatetime)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=_TickingQuotes()),
    )

    # Quote ticked 1.5s AFTER initial entry clock (0.5s BEFORE post-fetch quote_now) -> PASS.
    res = execution.submit_confirmed_tv_preset_paper(
        tmp_path, alert_id=str(staged["alert_id"]), qty=1, dry_run=True
    )
    assert res["ok"] is True and res["dry_run"] is True and res["symbol"] == "SQQQ"

    # Genuinely stale (7s old vs quote_now) and future (+3s vs quote_now) still fail closed.
    for bad_ts in (t0 - timedelta(seconds=5), t0 + timedelta(seconds=5)):
        clock_state["now"] = t0
        quote_ts["ts"] = bad_ts
        with pytest.raises(ValueError, match="Stale or future live quote"):
            execution.submit_confirmed_tv_preset_paper(
                tmp_path, alert_id=str(staged["alert_id"]), qty=1, dry_run=True
            )


@pytest.mark.usefixtures("last_closes_in_time")
def test_scanner_trf_block_separation_exchange_and_overnight_core3_regime() -> None:
    from datetime import timedelta

    from tier0_sota.live.scanner import normalize_tv_exchange

    # 1. Institutional round-lot/block FINRA TRF separation vs sub-100 retail odd-lot prints.
    agg = aggregate_finra_trf_ratios(
        [
            SimpleNamespace(symbol="NVDA", size=15, price=130.0, exchange="D"),
            SimpleNamespace(symbol="NVDA", size=600, price=130.0, exchange="D"),
            SimpleNamespace(symbol="NVDA", size=385, price=130.0, exchange="Q"),
        ]
    )
    assert agg["NVDA"]["darkpool_trf_ratio"] == pytest.approx(0.615)
    assert agg["NVDA"]["trf_block_ratio"] == pytest.approx(0.6)
    assert agg["NVDA"]["darkpool_block_count"] == 1

    # 2. TV exchange prefix normalization (ARCA/NYSEARCA -> AMEX).
    assert normalize_tv_exchange("ARCA") == "AMEX"
    assert normalize_tv_exchange("NYSEARCA") == "AMEX"
    assert normalize_tv_exchange("NASDAQ") == "NASDAQ"
    assert normalize_tv_exchange("NYSE") == "NYSE"
    assert normalize_tv_exchange("") is None

    # 3. OVERNIGHT core-3 (SPY/QQQ/SOXX without RSP) causal regime + prior-SIP TRF carryover
    #    + UV/Darkpool buildup retention (fail-closed extreme_mover_eligible=False) + flat reject.
    now_utc = datetime(2026, 11, 27, 2, 30, tzinfo=UTC)  # 21:30 ET OVERNIGHT
    on_start = now_utc - timedelta(minutes=45)

    def _trend_bars(base_px: float, step: float, vol: float = 5_000.0) -> list[SimpleNamespace]:
        return [
            _make_ts_bar(
                on_start + timedelta(minutes=i),
                base_px + i * step,
                base_px + (i + 1) * step,
                vol,
            )
            for i in range(45)
        ]

    # Early UV/Darkpool buildup candidate: +2.0% (< 3.5% extreme gate) with high TRF & UV ramp.
    amd_buildup = [
        _make_ts_bar(
            on_start + timedelta(minutes=i),
            150.0 + i * 0.065,
            150.065 + i * 0.065,
            30_000.0 if i >= 40 else 10_000.0,
        )
        for i in range(45)
    ]
    # Extreme mover: +5.2% with strong RVOL.
    nvda_ext = [
        _make_ts_bar(
            on_start + timedelta(minutes=i),
            130.0 + i * 0.15,
            130.15 + i * 0.15,
            40_000.0 if i >= 40 else 10_000.0,
        )
        for i in range(45)
    ]
    meta_flat = [
        _make_ts_bar(on_start + timedelta(minutes=i), 580.0, 580.05, 50.0) for i in range(45)
    ]

    class _OvernightCore3Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(
                req, "2026-11-25", {"NVDA": 130, "AMD": 150, "META": 580, "SOXL": 30}
            )

        def get_stock_bars(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "SPY": _trend_bars(600.0, 0.12, 20_000.0),
                    "QQQ": _trend_bars(500.0, 0.12, 20_000.0),
                    "SOXX": _trend_bars(220.0, 0.06, 15_000.0),
                    # RSP intentionally omitted to prove core-3 overnight regime works without RSP.
                    "SOXL": [_make_ts_bar(now_utc - timedelta(minutes=1), 30, 30, 100)],
                    "NVDA": nvda_ext,
                    "AMD": amd_buildup,
                    "META": meta_flat,
                }
            )

        def get_stock_trades(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "NVDA": [
                        SimpleNamespace(symbol="NVDA", size=800, price=136.5, exchange="D"),
                        SimpleNamespace(symbol="NVDA", size=200, price=136.5, exchange="Q"),
                    ],
                    "AMD": [
                        SimpleNamespace(symbol="AMD", size=500, price=153.0, exchange="D"),
                        SimpleNamespace(symbol="AMD", size=500, price=153.0, exchange="Q"),
                    ],
                }
            )

    class _ExchangeTradingClient(_FakeTradingClient):
        def get_asset(self, symbol: str) -> SimpleNamespace:
            exch = "ARCA" if symbol in DEFAULT_PIN_SYMBOLS else "NASDAQ"
            return SimpleNamespace(
                symbol=symbol,
                shortable=True,
                easy_to_borrow=True,
                exchange=SimpleNamespace(value=exch),
            )

        def get_all_assets(self, _req: object) -> list[SimpleNamespace]:
            return [self.get_asset(s) for s in (*DEFAULT_PIN_SYMBOLS, "NVDA", "AMD", "META")]

    scanner = ExtremeMoverScanner(
        screener_client=None,
        data_client=_OvernightCore3Data(),
        trading_client=_ExchangeTradingClient(),
    )
    doc = scanner.scan(top_k=15, now_utc=now_utc)
    assert doc["feed_sources"] == ["alpaca_boats", "finra_trf_exchange_d"]
    assert doc["macro_regime"]["regime"] == 1
    assert doc["macro_regime"]["regime_label"] == "BULL"
    assert doc["macro_regime"]["regime_basis"] == "core_3_spy_qqq_soxx"
    assert doc["macro_regime"]["core_benchmarks_used"] == ["SPY", "QQQ", "SOXX"]
    assert doc["macro_regime"]["qqq_session_pct"] > 0.0
    assert doc["macro_regime"]["soxx_session_pct"] > 0.0

    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert "META" not in by_sym  # flat sleepy stock still rejected
    assert by_sym["NVDA"]["extreme_mover_eligible"] is True
    assert by_sym["NVDA"]["watch_tier"] == "EXTREME_READY"
    assert by_sym["NVDA"]["exchange"] == "NASDAQ"
    assert by_sym["NVDA"]["darkpool_trf_ratio"] == pytest.approx(0.8)
    assert by_sym["NVDA"]["trf_block_ratio"] == pytest.approx(0.8)
    assert by_sym["NVDA"]["darkpool_block_count"] == 1
    assert by_sym["NVDA"]["darkpool_trf_source"] == "prior_sip_trf_carryover"
    assert by_sym["NVDA"]["rvol"] == by_sym["NVDA"]["rvol_normalized"]
    assert by_sym["NVDA"]["change_pct"] == by_sym["NVDA"]["session_move_pct"]

    assert by_sym["AMD"]["extreme_mover_eligible"] is False
    assert by_sym["AMD"]["watch_tier"] == "UV_DARKPOOL_BUILDUP"
    assert by_sym["AMD"]["darkpool_trf_ratio"] == pytest.approx(0.5)
    assert by_sym["SOXL"]["exchange"] == "AMEX"

    bundle = build_live_lane_preset_bundle(doc)
    b_by_sym = {r["symbol"]: r for r in bundle["top_potential_symbols"]}
    assert b_by_sym["NVDA"]["entry_eligible"] is True
    assert b_by_sym["NVDA"]["exchange"] == "NASDAQ"
    assert b_by_sym["NVDA"]["trf_block_ratio"] == pytest.approx(0.8)
    assert b_by_sym["AMD"]["entry_eligible"] is False
    assert b_by_sym["AMD"]["entry_hold_reason"] == "UV_DARKPOOL_EARLY_BUILDUP"


def test_performance_grafana_breaker_and_tv_darkpool_prometheus_otel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = mock.Mock(wraps=datetime)
    clock.now.side_effect = datetime(2026, 11, 26, 15, tzinfo=UTC).astimezone
    monkeypatch.setattr(performance, "datetime", clock)
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    pa1 = coord.lanes["ALPACA_PA1"]
    pa1.write_status(equity=98_000.0, session="OVERNIGHT")
    with duckdb.connect(str(pa1.duckdb_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS paper_daily_fuse "
            "(day DATE PRIMARY KEY, account_id VARCHAR, tripped BOOLEAN)"
        )
        conn.execute("INSERT INTO paper_daily_fuse VALUES ('2026-11-26', 'acct-1', TRUE)")

    pack = tmp_path / "tv_sota_pack"
    pack.mkdir(parents=True, exist_ok=True)
    retired = {"tier0_omni_sota_24x5.pine": "b" * 64}
    (pack / "tv_compounding_manifest.json").write_text(
        json.dumps({"pine_omni_sha256": "b" * 64, "pine_shas": retired})
    )
    complete_pack(pack)
    assert performance._collect_tv_half_auto_telemetry(tmp_path)["pine_shas"] == retired
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "feed_sources": ["alpaca_boats", "finra_trf_exchange_d"],
                "macro_regime": {"regime": -1, "regime_label": "CRASH"},
                "entries": [
                    {
                        "symbol": "SOXS",
                        "extreme_mover_eligible": True,
                        "unusual_volume_buildup": True,
                        "darkpool_trf_ratio": 0.48,
                    },
                    {
                        "symbol": "AMD",
                        "extreme_mover_eligible": False,
                        "unusual_volume_buildup": True,
                        "darkpool_trf_ratio": 0.41,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (pack / "live_half_auto_tickets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-half-auto-tickets.v1",
                "active_session": "OVERNIGHT",
                "schema_validated_count": 1,
                "tickets": [{"symbol": "SOXS", "action_gate": "READY_HALF_AUTO_HEDGE"}],
                "standby_presets": [{"symbol": "AMD", "action_gate": "MONITOR_ONLY"}],
            }
        ),
        encoding="utf-8",
    )
    (pack / "tv_compounding_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-compounding-manifest.v1",
                "active_session": "OVERNIGHT",
                "tickets_count": 1,
                "artifacts": {"order_presets_json": "tv_order_presets.json"},
                "staged_count": 1,
                "unusual_vol_count": 2,
                "darkpool_hits_count": 2,
                "darkpool_trf_covered_count": 2,
                "pine_omni_sha256": "a" * 64,
                "pine_shas": {"tier0_pure_upstream_sota_24x5.pine": "a" * 64},
                "top_symbols": [{"symbol": "SOXS", "side": "BUY", "score": 52.0}],
            }
        ),
        encoding="utf-8",
    )
    (pack / "finos_tv_cockpit.json").write_text(
        json.dumps({"openbb_rows": [{"symbol": "SOXS", "darkpool_trf_ratio": 0.48}]}),
        encoding="utf-8",
    )
    (pack / "tv_order_presets.json").write_text(
        json.dumps({"schema_version": "tier0.tv-order-presets.v1", "presets": []}),
        encoding="utf-8",
    )

    prom_path = tmp_path / "paper_farm_metrics.prom"
    manifest = aggregate_paper_farm_performance(tmp_path, prom_output_path=prom_path)
    assert manifest["per_lane"]["ALPACA_PA1"]["breaker_latched"] is True
    assert manifest["summary"]["any_breaker_latched"] is True
    tv_meta = manifest["tv_half_auto"]
    assert tv_meta["ready_tickets_count"] == 1
    assert tv_meta["standby_presets_count"] == 1
    assert tv_meta["unusual_vol_count"] == 2
    assert tv_meta["darkpool_hits_count"] == 2
    assert tv_meta["darkpool_trf_covered_count"] == 2
    assert tv_meta["scanner_ranked_count"] == 2
    assert tv_meta["scanner_extreme_eligible_count"] == 1
    assert tv_meta["macro_regime"] == -1
    assert tv_meta["order_presets_present"] is True
    assert tv_meta["finos_tv_cockpit_present"] is True

    finos = json.loads((tmp_path / "finos_paper_farm_performance.json").read_text(encoding="utf-8"))
    assert finos["tv_openbb_rows"] == [{"symbol": "SOXS", "darkpool_trf_ratio": 0.48}]

    telemetry = record_paper_farm_telemetry(manifest, prom_output_path=prom_path)
    for prom_name in (
        "tier0_drawdown_breaker_latched",
        "tier0_tv_half_auto_ready_tickets_count",
        "tier0_tv_half_auto_standby_presets_count",
        "tier0_tv_half_auto_unusual_vol_count",
        "tier0_tv_half_auto_darkpool_hits_count",
        "tier0_tv_half_auto_darkpool_trf_covered_count",
        "tier0_scanner_ranked_count",
        "tier0_scanner_extreme_eligible_count",
        "tier0_scanner_macro_regime",
    ):
        assert prom_name in telemetry["prometheus_text"]
    assert {
        "tier0.drawdown_breaker.latched",
        "tier0.tv_half_auto.ready_tickets_count",
        "tier0.tv_half_auto.standby_presets_count",
        "tier0.tv_half_auto.unusual_vol_count",
        "tier0.tv_half_auto.darkpool_hits_count",
        "tier0.scanner.ranked_count",
        "tier0.scanner.macro_regime",
    } <= set(telemetry["otel_metric_names"])

    grafana_path = (
        Path(__file__).resolve().parent.parent
        / "docker"
        / "grafana"
        / "dashboards"
        / "tier0-sota-observability.json"
    )
    dash = json.loads(grafana_path.read_text(encoding="utf-8"))
    assert len(dash["panels"]) >= 6
    exprs = " ".join(t.get("expr", "") for p in dash["panels"] for t in p.get("targets", []))
    assert "tier0_drawdown_breaker_latched" in exprs
    assert "tier0_tv_half_auto_darkpool_hits_count" in exprs


def test_dagster_reflection_and_mcp_tv_compounding_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dagster import AssetsDefinition
    from scripts import nautilus_mcp_server as mcp_srv
    from scripts import run_compounding_reflection as rcr

    from tier0_sota.definitions import (
        defs,
        frontier_trigger_telemetry,
        paper_farm_performance_snapshot,
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests_dir = tmp_path / "manifests"
    pack_dir = manifests_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    import hashlib

    from tier0_sota.live.performance import compute_paper_farm_performance_payload_sha256

    perf_doc: dict[str, Any] = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "summary": {"combined_equity_usd": 500_000.0},
        "per_lane": {"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        "tv_half_auto": {
            "active_session": "OVERNIGHT",
            "tickets_count": 2,
            "ready_tickets_count": 1,
            "standby_presets_count": 4,
            "staged_presets_total": 3,
            "duckdb_audit_rows": 12,
            "unusual_vol_count": 3,
            "darkpool_hits_count": 2,
            "darkpool_trf_covered_count": 5,
        },
    }
    perf_doc["payload_sha256"] = compute_paper_farm_performance_payload_sha256(perf_doc)
    perf_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    perf_path.write_text(json.dumps(perf_doc), encoding="utf-8")
    perf_sha = hashlib.sha256(perf_path.read_bytes()).hexdigest()
    (manifests_dir / "paper_farm_live_performance_manifest.json.sha256").write_text(
        f"{perf_sha}  {perf_path.name}\n",
        encoding="utf-8",
    )
    (manifests_dir / "paper_farm_execution_status.json").write_text(
        json.dumps({"status": "SUPERVISING", "paper_only": True, "live_execution_enabled": False}),
        encoding="utf-8",
    )
    (manifests_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "ranked_count": 2,
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "entries": [
                    {
                        "symbol": "NVDA",
                        "extreme_mover_eligible": True,
                        "unusual_volume_buildup": True,
                        "darkpool_trf_ratio": 0.44,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifests_dir / "live_lane_order_preset_bundle.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-lane-preset-bundle.v1",
                "tca_calibration_ok": True,
                "top_potential_symbols": [{"symbol": "NVDA"}],
            }
        ),
        encoding="utf-8",
    )
    comp_path = pack_dir / "tv_compounding_manifest.json"
    comp_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-compounding-manifest.v1",
                "active_session": "OVERNIGHT",
                "tickets_count": 2,
                "ready_tickets_count": 1,
                "standby_presets_count": 4,
                "staged_count": 3,
                "duckdb_audit_rows": 12,
                "unusual_vol_count": 3,
                "darkpool_hits_count": 2,
                "darkpool_trf_covered_count": 5,
                "pine_omni_sha256": "b" * 64,
                "standby_darkpool_hits_count": 0,
                "standby_unusual_vol_count": 0,
                "staged_presets_total": 3,
                "pine_shas": {"tier0_pure_upstream_sota_24x5.pine": "b" * 64},
            }
        ),
        encoding="utf-8",
    )

    from tier0_sota.openbb_backend import build_native_dashboard_manifest as dashboard

    with monkeypatch.context() as patch:
        patch.setattr(dashboard, "MANIFEST_DIR", manifests_dir)
        patch.setattr(dashboard, "TEARSHEETS_DIR", tmp_path / "absent")
        patch.setattr(dashboard, "_http_probe", lambda *a, **kw: (503, "DOWN", b""))
        for name in ("_probe_grafana", "_probe_mlflow", "_probe_optuna"):
            patch.setattr(dashboard, name, lambda: (503, "DOWN", 0, 0))
        patch.setattr(dashboard, "_probe_dagster", lambda: (503, "DOWN", 0))
        surface = dashboard.build_manifest(openbb_widgets_count=1)["surfaces"][-1]
        assert surface["counts_summary"] is None and surface["reason"]

        from tier0_sota.openbb_backend import main as page

        patch.setattr(page, "TV_PACK_DIR", pack_dir)
        patch.setattr(page, "_raw_telemetry", lambda: ({}, {}))
        stale = {"symbol": "NVDA", "tv_staged_tickets_count": 8, "tv_staged_presets_count": 9}
        patch.setattr(
            page,
            "_query_unified_summary_parquet",
            lambda *_: {"columnDefs": [], "rowData": [stale]},
        )
        row = page.persymbol_unified_scorecard()["rowData"][0]
        assert row["tv_staged"] is None and row["tv_reason"]
        assert "tv_staged_tickets_count" not in row and "tv_staged_presets_count" not in row

    snapshot = paper_farm_performance_snapshot()
    assert isinstance(snapshot, dict)
    missing = snapshot["tv_half_auto"]
    assert missing["tickets_count"] is None and missing["reason"]
    complete_pack(pack_dir)

    # Exact 14 Dagster assets preserved + TV compounding telemetry surfaced.
    asset_names = sorted(
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    )
    assert len(asset_names) == 14
    snap = paper_farm_performance_snapshot()
    assert isinstance(snap, dict)
    assert snap["present"] is True
    assert snap["valid"] is True
    assert snap["canonical_payload_integrity_verified"] is True
    assert snap["raw_producer_witness_verified"] is True
    assert snap["witness_status"] == "matched"
    tv_snap = snap["tv_half_auto"]
    assert isinstance(tv_snap, dict)
    assert tv_snap["darkpool_hits_count"] == 2
    assert tv_snap["semi_auto_confirmed"] is False
    frontier = frontier_trigger_telemetry()
    assert isinstance(frontier, dict)
    tv_frontier = frontier["tv_half_auto_compounding"]
    assert isinstance(tv_frontier, dict)
    assert tv_frontier["standby_presets_count"] == 4

    # Compounding reflection merges TV compounding + movers manifest cleanly.
    import shutil

    isolated = shutil.copytree(manifests_dir, tmp_path / "offline-reflection")
    refl = rcr.run_compounding_reflection(offline=True, manifest_dir=isolated)
    assert not (manifests_dir / "compounding_feedback_policy_manifest.json").exists()
    # Its default Optuna store and Inspect logs sit inside this test's own folder.
    assert Path(refl["optuna"]["storage_path"]).resolve().is_relative_to(tmp_path.resolve())
    assert Path(refl["optuna"]["storage_path"]).is_file()
    assert Path(refl["inspect"]["log_dir"]).resolve().is_relative_to(tmp_path.resolve())
    assert refl["tv_half_auto"]["darkpool_hits_count"] == 2
    assert refl["tv_half_auto"]["standby_presets_count"] == 4
    assert refl["tv_half_auto"]["semi_auto_confirmed"] is False

    # FastMCP keeps exact 11 tools and exposes sibling TV sync + admits TV schemas.
    wl_mov = mcp_srv.get_live_watchlist_manifest(
        str(manifests_dir / "live_whole_market_movers_manifest.json")
    )
    assert wl_mov["ok"] is True
    assert wl_mov["tv_sync"]["preset_bundle_count"] == 1
    assert wl_mov["tv_sync"]["tv_compounding"]["darkpool_hits_count"] == 2

    wl_comp = mcp_srv.get_live_watchlist_manifest(str(comp_path))
    assert wl_comp["ok"] is True
    assert wl_comp["schema_version"] == "tier0.tv-compounding-manifest.v1"

    pf_res = mcp_srv.get_live_performance_manifest(
        str(manifests_dir / "paper_farm_live_performance_manifest.json")
    )
    assert pf_res["ok"] is True
    assert pf_res["tv_compounding"]["darkpool_hits_count"] == 2
    assert pf_res["execution_status_snapshot"]["status"] == "SUPERVISING"

    (pack_dir / "tv_mcp_sync_receipt.json").write_text('{"error":"REFRESH_FAILED"}')
    assert mcp_srv.get_live_watchlist_manifest(str(comp_path))["ok"] is False
    pf = mcp_srv.get_live_performance_manifest(str(perf_path))
    assert pf["tv_compounding"] is None and pf["tv_half_auto"] is None
    assert pf["ticket_pack"]["reason"] == "REFRESH_FAILED"
    tv = rcr._collect_tv_compounding_summary(manifests_dir, perf_doc)
    assert tv["tickets_count"] is None and tv["reason"] == "REFRESH_FAILED"


def test_phase3_1000rpm_3000rpm_venue_handles_tv_coordination_and_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import nautilus_mcp_server as mcp_srv

    from tier0_sota.live.paper_farm import resolve_alpaca_paper_venue_profile
    from tier0_sota.live.runner import reconcile_staged_tv_presets_for_engine

    # 1. TIER0_ALPACA_RPM resolution (1000 Pro-Line default, explicit 200 opt-down, and bounds).
    assert resolve_alpaca_paper_venue_profile(env={}) == ("ALPACA_PAPER_1000", 1000)
    assert resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "200"}) == (
        "ALPACA_PAPER_200",
        200,
    )
    assert resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "ALPACA_PAPER_200"}) == (
        "ALPACA_PAPER_200",
        200,
    )
    assert resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "1000"}) == (
        "ALPACA_PAPER_1000",
        1000,
    )
    assert resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "ALPACA_PAPER_1000"}) == (
        "ALPACA_PAPER_1000",
        1000,
    )
    for bad in ("0", "1001", "-5", "bogus"):
        with pytest.raises(ValueError):
            resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": bad})

    # 2. PaperFarmCoordinator wired with 3x1000rpm Alpaca Pro-Line + 3000rpm IBKR = 6000rpm.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    for acct, lane in coord.lanes.items():
        assert lane.venue_profile == "ALPACA_PAPER_1000"
        assert lane.rate_budget.max_rpm == 1000
        assert lane.rate_budget.exit_reserve_rpm == 100
        st = lane.write_status(equity=100_000.0, session="RTH")
        assert st["venue_profile"] == "ALPACA_PAPER_1000"
        assert st["rate_budget_max_rpm"] == 1000 and st["exit_reserve_rpm"] == 100
        assert acct in ALPACA_LANE_PROFILES

    ib_st = coord.ibkr.write_status(gateway_ready=False, tcp_reachable=False, equity=None)
    assert ib_st["venue_profile"] == "IBKR_PAPER_4002"
    assert ib_st["rate_budget_max_rpm"] == 3000 and ib_st["exit_reserve_rpm"] == 300

    with pytest.raises(PermissionError, match="live_execution_enabled=False"):
        AlpacaPaperLane(
            "ALPACA_PA1",
            tmp_path,
            _FakeTradingClient(),
            CrossLaneSymbolLock(),
            venue_profile="ALPACA_LIVE_PRO_LINE_1000",
        )

    handles = coord.venue_order_handles(session="OVERNIGHT")
    assert handles["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert handles["combined_max_rpm"] == 6000
    assert handles["combined_exit_reserve_rpm"] == 600
    assert handles["combined_entry_modify_rpm_budget"] == 5400
    assert handles["live_execution_enabled"] is False
    assert handles["venues"]["ALPACA_PAPER_1000"]["max_rpm"] == 1000
    assert handles["venues"]["IBKR_PAPER_4002"]["max_rpm"] == 3000
    assert handles["venues"]["ALPACA_LIVE_PRO_LINE_1000"]["executable_now"] is False

    # 3. Guard lock_tier tracking & serialized active_positions snapshot for TV cockpit.
    pa1 = coord.lanes["ALPACA_PA1"]
    parent_order = SimpleNamespace(
        id="ord-nvda-1",
        status=SimpleNamespace(value="filled"),
        filled_qty="10",
        filled_avg_price="100.00",
    )
    guard = execution.Guard(
        lane=pa1,
        client_id="noesis-guard-1",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.00"),
        stop=Decimal("98.00"),
        natr=Decimal("0.020"),
        entered_session="RTH",
        triggered=False,
        parent=parent_order,
    )
    monkeypatch.setattr(guard, "save", lambda: None)
    guard.on_price(Decimal("104.50"), "RTH")
    assert guard.lock_tier >= 3
    assert guard.stop > Decimal("100.00")
    pos_snap = guard.to_position_snapshot("RTH")
    assert pos_snap["symbol"] == "NVDA" and pos_snap["account"] == "ALPACA_PA1"
    assert pos_snap["venue_profile"] == "ALPACA_PAPER_1000"
    assert pos_snap["lock_tier"] >= 3 and pos_snap["order_mode"] == "STOP_MARKET"

    # 4. Fail-closed TV <-> Engine coordination manifest (never auto-submits!).
    assert coord.symbol_lock.try_claim("SOXL", "ALPACA_PA1") is True
    pack_dir = tmp_path / "tv_sota_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "paper_only": True,
                "live_execution_enabled": False,
                "active_positions": [pos_snap],
                "active_positions_count": 1,
                "venue_order_handles": handles,
            }
        ),
        encoding="utf-8",
    )
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "semi_auto_confirmed": False,
                "presets": [
                    {
                        "alert_id": "a1b2c3d4",
                        "symbol": "PLTR",
                        "side": "BUY",
                        "qty": 1,
                        "session": "RTH",
                        "venue": "ALPACA",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "trigger_price": 125.00,
                        "natr_pct": 0.022,
                        "rvol": 3.4,
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "deadbeef",
                        "symbol": "AMD",
                        "side": "BUY",
                        "qty": 1,
                        "session": "RTH",
                        "venue": "ALPACA",
                        "venue_profile": "ALPACA_LIVE_PRO_LINE_1000",
                        "trigger_price": 150.00,
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "c0ffee01",
                        "symbol": "SOXL",
                        "side": "BUY",
                        "qty": 1,
                        "session": "RTH",
                        "venue": "ALPACA",
                        "trigger_price": 42.00,
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "1b2r4002",
                        "symbol": "TSLA",
                        "side": "SELL",
                        "qty": 1,
                        "session": "RTH",
                        "venue": "IBKR",
                        "venue_profile": "IBKR_PAPER_4002",
                        "trigger_price": 260.00,
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "badqty05",
                        "symbol": "META",
                        "side": "BUY",
                        "qty": 5,
                        "session": "RTH",
                        "venue": "ALPACA",
                        "trigger_price": 500.00,
                        "semi_auto_confirmed": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    coord_doc = reconcile_staged_tv_presets_for_engine(
        tmp_path, coord, "RTH", tca_allows_entry=True
    )
    coord_path = pack_dir / "tv_engine_coordination_manifest.json"
    before_coord = coord_path.read_bytes()
    foreign = pack_dir / "foreign.pine"
    foreign.write_text("retired")
    evaluated = reconcile_staged_tv_presets_for_engine(
        tmp_path, coord, "RTH", tca_allows_entry=True, publish=False
    )
    assert evaluated["coordination_decisions"] == coord_doc["coordination_decisions"]
    assert coord_path.read_bytes() == before_coord
    foreign.unlink()
    assert coord_doc["schema_version"] == "tier0.tv-engine-coordination.v1"
    assert coord_doc["paper_only"] is True
    assert coord_doc["semi_auto_confirmed"] is False
    assert coord_doc["live_execution_enabled"] is False
    assert coord_doc["auto_submit_enabled"] is False
    assert coord_doc["staged_alerts_evaluated"] == 5
    assert coord_doc["ready_for_operator_confirm_count"] == 1
    assert coord_doc["blocked_count"] == 4
    assert coord_doc["active_positions_count"] == 2  # NVDA guard + SOXL symbol_lock

    by_id = {d["alert_id"]: d for d in coord_doc["coordination_decisions"]}
    assert by_id["a1b2c3d4"]["discipline_gate"] == "READY_FOR_OPERATOR_CONFIRM"
    assert by_id["a1b2c3d4"]["target_account"] == "ALPACA_PA1"
    assert by_id["a1b2c3d4"]["auto_submitted"] is False
    assert by_id["a1b2c3d4"]["nautilus_sandbox_parity"]["parity_ok"] is True
    assert by_id["a1b2c3d4"]["nautilus_sandbox_parity"]["max_order_submit_rate"] == "25/00:00:01"
    assert by_id["deadbeef"]["discipline_gate"] == "HOLD_LIVE_PROFILE_REFUSED"
    assert by_id["c0ffee01"]["discipline_gate"] == "SYMBOL_LOCKED_BY_ALPACA_PA1"
    assert by_id["1b2r4002"]["discipline_gate"] == "IBKR_PAPER_4002_SOCKET_UNAVAILABLE"
    assert by_id["badqty05"]["discipline_gate"] == "QTY_MUST_BE_1"
    assert all(len(c.orders) == 0 for c in clients.values())

    # Alpaca OVERNIGHT SHORT fails closed; tripped breakers across all lanes fail closed.
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "semi_auto_confirmed": False,
                "presets": [
                    {
                        "alert_id": "ovnshort1",
                        "symbol": "NVDA",
                        "side": "SELL",
                        "qty": 1,
                        "session": "OVERNIGHT",
                        "venue": "ALPACA",
                        "semi_auto_confirmed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ovn_doc = reconcile_staged_tv_presets_for_engine(
        tmp_path, coord, "OVERNIGHT", tca_allows_entry=True
    )
    assert (
        ovn_doc["coordination_decisions"][0]["discipline_gate"]
        == "ALPACA_OVERNIGHT_SHORT_UNSUPPORTED_ROUTE_IBKR_OR_INVERSE"
    )
    for lane in coord.lanes.values():
        lane.breaker.tripped = True
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "semi_auto_confirmed": False,
                "presets": [
                    {
                        "alert_id": "brk01",
                        "symbol": "PLTR",
                        "side": "BUY",
                        "qty": 1,
                        "session": "RTH",
                        "venue": "ALPACA",
                        "semi_auto_confirmed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    brk_doc = reconcile_staged_tv_presets_for_engine(tmp_path, coord, "RTH", tca_allows_entry=True)
    assert brk_doc["any_breaker_tripped"] is True
    assert brk_doc["coordination_decisions"][0]["discipline_gate"] == "READY_FOR_OPERATOR_CONFIRM"
    # Strict rejecting control: active PAPER account gates across all lanes block entry.
    for lane in coord.lanes.values():
        lane._account_entries_gated = True
    gated_doc = reconcile_staged_tv_presets_for_engine(
        tmp_path, coord, "RTH", tca_allows_entry=True
    )
    assert (
        gated_doc["coordination_decisions"][0]["discipline_gate"]
        == "ALL_ALPACA_LANES_BREAKER_TRIPPED_OR_UNAVAILABLE"
    )

    # Restore RTH manifest for performance + MCP verification.
    for lane in coord.lanes.values():
        lane.breaker.tripped = False
        lane._account_entries_gated = False
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "semi_auto_confirmed": False,
                "presets": [
                    {
                        "alert_id": "a1b2c3d4",
                        "symbol": "PLTR",
                        "side": "BUY",
                        "qty": 1,
                        "session": "RTH",
                        "venue": "ALPACA",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "trigger_price": 125.00,
                        "semi_auto_confirmed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    reconcile_staged_tv_presets_for_engine(tmp_path, coord, "RTH", tca_allows_entry=True)

    # 5. Performance aggregator + FINOS + Prometheus + unitless OTel telemetry.
    complete_pack(pack_dir)
    prom_path = tmp_path / "paper_farm_metrics.prom"
    perf = aggregate_paper_farm_performance(tmp_path, prom_output_path=prom_path)
    assert perf["tv_half_auto"]["coordination_present"] is True
    assert perf["tv_half_auto"]["coordination_evaluated_count"] == 1
    assert perf["tv_half_auto"]["coordination_ready_count"] == 1
    assert perf["tv_half_auto"]["active_trailed_positions_count"] == 1
    assert perf["finos_openbb"]["active_positions"][0]["symbol"] == "NVDA"
    assert perf["finos_openbb"]["venue_order_handles"]["combined_max_rpm"] == 6000

    tel = record_paper_farm_telemetry(perf, prom_output_path=prom_path)
    for prom_name in (
        "tier0_tv_engine_coordination_evaluated_count",
        "tier0_tv_engine_coordination_ready_count",
        "tier0_paper_farm_active_trailed_positions",
        "tier0_venue_order_handle_max_rpm",
        "tier0_venue_order_handle_exit_reserve_rpm",
    ):
        assert prom_name in tel["prometheus_text"]
    assert {
        "tier0.tv_engine_coordination.evaluated_count",
        "tier0.tv_engine_coordination.ready_count",
        "tier0.paper_farm.active_trailed_positions",
        "tier0.venue_order_handle.max_rpm",
        "tier0.venue_order_handle.exit_reserve_rpm",
    } <= set(tel["otel_metric_names"])

    # 6. FastMCP server: exact 11 tools + ALPACA_PAPER_1000 + coordination + fail-closed LIVE.
    vp_info = mcp_srv.inspect_venue_profile("ALPACA_PAPER_1000", session="PRE_MARKET")
    assert vp_info["allowed"] is True and vp_info["max_rpm"] == 1000
    assert vp_info["order_handle_spec"]["limit_collar_bps"] == 35.0
    assert vp_info["order_handle_spec"]["exit_reserve_rpm"] == 100

    wl_coord = mcp_srv.get_live_watchlist_manifest(
        str(pack_dir / "tv_engine_coordination_manifest.json")
    )
    assert wl_coord["ok"] is True
    assert wl_coord["schema_version"] == "tier0.tv-engine-coordination.v1"

    pf_mcp = mcp_srv.get_live_performance_manifest(
        str(tmp_path / "paper_farm_live_performance_manifest.json")
    )
    assert pf_mcp["ok"] is True
    assert pf_mcp["tv_engine_coordination"]["ready_for_operator_confirm_count"] == 1

    smoke = mcp_srv.run_smoke_check()
    assert smoke["ok"] is True and smoke["tools_count"] == 11


def test_alpaca_paper_1000_full_matrix_runner_execution_and_tv_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from tier0_sota.live import runner
    from tier0_sota.live.paper_farm import IBKR_PAPER_ACCOUNT

    # (1) PaperFarmCoordinator.venue_order_handles() across default 3600rpm vs 6000rpm
    #     across ALL 4 sessions (RTH/PRE_MARKET/AFTER_HOURS/OVERNIGHT) & ALL 3 NATR schedules.
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)
    default_clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    default_farm = PaperFarmCoordinator(tmp_path / "default200", alpaca_clients=default_clients)
    def_handles = default_farm.venue_order_handles(session="RTH", trailing_schedule="baseline")
    assert def_handles["alpaca_venue_profile"] == "ALPACA_PAPER_200"
    assert def_handles["combined_max_rpm"] == 3600
    assert def_handles["combined_exit_reserve_rpm"] == 360
    assert def_handles["combined_entry_modify_rpm_budget"] == 3240

    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    pro_clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    pro_farm = PaperFarmCoordinator(tmp_path / "pro1000", alpaca_clients=pro_clients)
    expected_sessions = {
        "RTH": ("STOP_MARKET", 0.0, False),
        "PRE_MARKET": ("STOP_LIMIT", 35.0, True),
        "AFTER_HOURS": ("STOP_LIMIT", 35.0, True),
        "OVERNIGHT": ("STOP_LIMIT", 50.0, True),
    }
    for sess, (exp_mode, exp_collar, exp_outside) in expected_sessions.items():
        for sched in ("tight_near_lossless", "baseline", "wide_natr_adaptive"):
            handles = pro_farm.venue_order_handles(session=sess, trailing_schedule=sched)
            assert handles["paper_only"] is True
            assert handles["live_execution_enabled"] is False
            assert handles["session"] == sess
            assert handles["trailing_schedule"] == sched
            assert handles["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
            assert handles["alpaca_per_lane_max_rpm"] == 1000
            assert handles["ibkr_venue_profile"] == "IBKR_PAPER_4002"
            assert handles["combined_max_rpm"] == 6000
            assert handles["combined_exit_reserve_rpm"] == 600
            assert handles["combined_entry_modify_rpm_budget"] == 5400
            assert set(handles["per_account"]) == set(ALPACA_LANE_PROFILES) | {IBKR_PAPER_ACCOUNT}
            for acct, spec in handles["per_account"].items():
                assert spec["session_order_mode"] == exp_mode
                assert spec["limit_collar_bps"] == exp_collar
                assert spec["outside_rth"] is exp_outside
                assert spec["trailing_schedule"] == sched
                assert 0.0 < spec["initial_max_loss_pct"] <= 0.02
                assert spec["paper_only"] is True and spec["live_execution_enabled"] is False
                if acct == IBKR_PAPER_ACCOUNT:
                    assert spec["effective_max_rpm"] == 3000
                    assert spec["effective_exit_reserve_rpm"] == 300
                    assert spec["effective_entry_modify_rpm_budget"] == 2700
                else:
                    assert spec["venue_profile"] == "ALPACA_PAPER_1000"
                    assert spec["effective_max_rpm"] == 1000
                    assert spec["effective_exit_reserve_rpm"] == 100
                    assert spec["effective_entry_modify_rpm_budget"] == 900
                    assert spec["max_rps"] == 25
                    assert spec["max_concurrent_trailed_positions"] == 10

    # (2) runner.main() --alpaca-rpm fail-closed validation + --observe 6000rpm status manifest.
    obs_dir = tmp_path / "runner_obs"
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)
    for bad_flag in ("ALPACA_LIVE_PRO_LINE_1000", "1001", "0", "bogus"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["runner", "--observe", "--manifest-dir", str(obs_dir), "--alpaca-rpm", bad_flag],
        )
        with pytest.raises(ValueError):
            runner.main()

    from requests import Request, Response, Session
    from requests.adapters import HTTPAdapter
    from requests.hooks import dispatch_hook

    from tier0_sota.live.scanner import ObserverDeadlineHTTPAdapter

    class _ObserveBroker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self._session = Session()

    obs_clients = {acct: _ObserveBroker() for acct in ALPACA_LANE_PROFILES}
    no_outbound = mock.Mock(side_effect=AssertionError("Unexpected observer HTTP request"))
    monkeypatch.setattr(HTTPAdapter, "send", no_outbound)
    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(
        runner,
        "PaperFarmCoordinator",
        lambda mdir: PaperFarmCoordinator(mdir, alpaca_clients=obs_clients),
    )
    monkeypatch.setattr(runner, "ibkr_health", lambda _ibkr: False)
    monkeypatch.setattr(runner, "refresh_accounts", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner.engine, "classify_us_equity_session_et", lambda _ns: "RTH")

    class _StubScanner:
        data_client = None

        def scan(self, *, top_k: int, output_path: Path) -> dict[str, Any]:
            doc = {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "session": "RTH",
                "ranked_count": 0,
                "macro_regime": {"regime": 1},
                "entries": [],
            }
            output_path.write_text(json.dumps(doc), encoding="utf-8")
            return doc

    monkeypatch.setattr(runner.ExtremeMoverScanner, "from_env", lambda **_kw: _StubScanner())
    monkeypatch.setattr(
        runner,
        "refresh_tickets_from_paths",
        lambda **_kw: {"staged_count": 0, "standby_presets": []},
    )
    monkeypatch.setenv("TIER0_OTLP_METRICS_URL", "")
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--observe", "--manifest-dir", str(obs_dir), "--alpaca-rpm", "1000"],
    )
    runner.main()
    for broker in obs_clients.values():
        session = broker._session
        adapter = session.get_adapter("https://fixture.invalid")
        assert isinstance(adapter, ObserverDeadlineHTTPAdapter)
        assert session.get_adapter("http://fixture.invalid") is adapter
        assert adapter.cycle._check_response in session.hooks["response"]
        response = Response()
        response.status_code = 200
        response.request = session.prepare_request(
            Request("GET", "https://fixture.invalid/v2/account")
        )
        assert dispatch_hook("response", session.hooks, response) is response
        session.close()
    no_outbound.assert_not_called()
    obs_out = json.loads(capsys.readouterr().out)
    assert obs_out["combined_max_rpm"] == 6000
    assert obs_out["paper_only"] is True and obs_out["live_execution_enabled"] is False
    status_doc = json.loads(
        (obs_dir / "paper_farm_live_auto_entry_status.json").read_text(encoding="utf-8")
    )
    assert status_doc["combined_max_rpm"] == 6000
    assert status_doc["venue_order_handles"]["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert status_doc["venue_order_handles"]["combined_exit_reserve_rpm"] == 600
    for acct in ALPACA_LANE_PROFILES:
        acct_row = status_doc["accounts"][acct]
        assert acct_row["execution_venue_profile"] == "ALPACA_PAPER_1000"
        assert acct_row["rate_limit_rpm"] == 1000
        assert acct_row["exit_reserve_rpm"] == 100
    assert (
        status_doc["accounts"][IBKR_PAPER_ACCOUNT]["execution_venue_profile"] == "IBKR_PAPER_4002"
    )
    assert status_doc["accounts"][IBKR_PAPER_ACCOUNT]["rate_limit_rpm"] == 3000
    assert status_doc["accounts"][IBKR_PAPER_ACCOUNT]["exit_reserve_rpm"] == 300

    # (3) execution.run_execution() under TIER0_ALPACA_RPM=1000 emits 6000rpm handles + guard snap.
    exec_dir = tmp_path / "exec_1000"
    exec_dir.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")

    class _Exec1000Broker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.identity = uuid4()

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_clock(self) -> SimpleNamespace:
            return SimpleNamespace(is_open=True)

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                tradable=True,
                shortable=True,
                easy_to_borrow=True,
                attributes=["overnight_tradable"],
            )

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, request: Any = None) -> list[Any]:
            return []

        def submit_order(self, req: Any) -> SimpleNamespace:
            self.orders.append(req)
            child = SimpleNamespace(
                id="child-1000",
                status=SimpleNamespace(value="held"),
                replaced_by=None,
                symbol=req.symbol,
                side=SimpleNamespace(value="sell"),
                stop_price=str(req.stop_loss.stop_price),
            )
            return SimpleNamespace(
                id="parent-1000",
                legs=[child],
                status=SimpleNamespace(value="new"),
                filled_qty="0",
                filled_avg_price=None,
            )

        def get_order_by_id(self, order_id: str, filter: Any = None) -> SimpleNamespace:
            req = self.orders[0]
            assert isinstance(req, LimitOrderRequest) and req.stop_loss is not None
            child = SimpleNamespace(
                id="child-1000",
                status=SimpleNamespace(value="held"),
                replaced_by=None,
                symbol=req.symbol,
                side=SimpleNamespace(value="sell"),
                stop_price=str(req.stop_loss.stop_price),
            )
            return SimpleNamespace(
                id=order_id,
                legs=[child],
                status=SimpleNamespace(value="new"),
                filled_qty="0",
                filled_avg_price=None,
            )

    exec_brokers = {acct: _Exec1000Broker() for acct in ALPACA_LANE_PROFILES}
    exec_farm = PaperFarmCoordinator(exec_dir, alpaca_clients=exec_brokers)

    class _ExecQuotes:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, SimpleNamespace]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=100.00, ask_price=100.02, timestamp=datetime.now(UTC)
                )
            }

    class _ExecStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.subscribed = threading.Event()

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.callback = callback
            if "NVDA" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if self.feed.value == "sip":
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="NVDA", price=100.01, timestamp=datetime.now(UTC))
                    )
                )
                stop_evt.set()
            assert stop_evt.wait(15)

        def stop(self) -> None:
            stop_evt.set()

    now_iso = datetime.now(UTC).isoformat()
    (exec_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "NVDA",
                        **MOVER_ADMISSION_EVIDENCE,
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "RTH",
                        "bar_close_utc": now_iso,
                        "natr_pct": 0.035,
                        "rvol_normalized": 4.2,
                        "last_price": 100.01,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: exec_farm)
    monkeypatch.setattr(execution, "StockDataStream", _ExecStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=_ExecQuotes()),
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")
    execution.run_execution(exec_dir, stop=stop_evt)
    exec_status = json.loads(
        (exec_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert exec_status["paper_only"] is True and exec_status["live_execution_enabled"] is False
    assert exec_status["venue_order_handles"]["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert exec_status["venue_order_handles"]["combined_max_rpm"] == 6000
    assert exec_status["venue_order_handles"]["combined_exit_reserve_rpm"] == 600

    # (4) runner.main() --confirm-tv-alert --alpaca-rpm ALPACA_PAPER_1000 --dry-run
    #     + fail-closed refusal of LIVE and non-ALPACA (IBKR) venue_profile in TV handoff.
    tv_dir = tmp_path / "tv_1000"
    rth_now = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)  # 11:00 ET RTH

    def stage_profile(symbol: str, profile: str) -> str:
        row = _stage_sample_tv_preset(
            tv_dir,
            staged_at=rth_now,
            symbol=symbol,
            venue=profile.split("_")[0],
            venue_profile=profile,
            side="BUY",
            session="RTH",
            trigger_price=125.00,
            stop_price=122.60,
            natr_pct=0.035,
            trailing_schedule="wide_natr_adaptive",
            order_type="STOP_MARKET",
            limit_collar_bps=0.0,
            rvol=4.2,
        )
        return str(row["alert_id"])

    paper_id = stage_profile("NVDA", "ALPACA_PAPER_1000")
    live_id = stage_profile("AMD", "ALPACA_LIVE_PRO_LINE_1000")
    ibkr_id = stage_profile("PLTR", "IBKR_PAPER_4002")

    tv_brokers = {acct: _TvConfirmBroker() for acct in ALPACA_LANE_PROFILES}
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)
    monkeypatch.setattr(
        execution,
        "PaperFarmCoordinator",
        lambda mdir: PaperFarmCoordinator(mdir, alpaca_clients=tv_brokers),
    )

    class _Tv1000Quotes:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, SimpleNamespace]:
            return {"NVDA": SimpleNamespace(bid_price=124.98, ask_price=125.02, timestamp=rth_now)}

    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=_Tv1000Quotes()),
    )

    class _FixedNow:
        @staticmethod
        def now(tz: object = None) -> datetime:
            return rth_now

    monkeypatch.setattr(execution, "datetime", _FixedNow)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--confirm-tv-alert",
            paper_id,
            "--manifest-dir",
            str(tv_dir),
            "--alpaca-rpm",
            "ALPACA_PAPER_1000",
            "--dry-run",
        ],
    )
    runner.main()
    tv_receipt = json.loads(capsys.readouterr().out)
    assert tv_receipt["ok"] is True and tv_receipt["dry_run"] is True
    assert tv_receipt["paper_only"] is True and tv_receipt["live_execution_enabled"] is False
    assert tv_receipt["lane_account"] == "ALPACA_PA1"
    assert tv_receipt["venue_profile"] == "ALPACA_PAPER_1000"
    handle = tv_receipt["order_handle_spec"]
    assert handle["max_rpm"] == 1000 and handle["max_rps"] == 25
    assert handle["exit_reserve_rpm"] == 100 and handle["entry_modify_rpm_budget"] == 900
    assert handle["max_concurrent_trailed_positions"] == 10
    assert handle["executable_now"] is True

    with pytest.raises(PermissionError, match="live_execution_enabled=False"):
        execution.submit_confirmed_tv_preset_paper(
            tv_dir,
            alert_id=live_id,
            qty=1,
            dry_run=True,
            now_utc=rth_now,
        )
    with pytest.raises(ValueError, match="ALPACA paper venue profile"):
        execution.submit_confirmed_tv_preset_paper(
            tv_dir,
            alert_id=ibkr_id,
            qty=1,
            dry_run=True,
            now_utc=rth_now,
        )
    assert all(len(b.orders) == 0 for b in tv_brokers.values())


def test_scanner_upgrade2_sip_conditions_borrow_status_ssr_and_bounded_funnel() -> None:
    from datetime import timedelta

    from alpaca.data.enums import MostActivesBy
    from alpaca.trading.enums import AssetBorrowStatus

    from tier0_sota.live.scanner import lookup_alpaca_paper_borrow

    # 1. SIP trade-condition decomposition: lit ISO sweeps ('F'), exclude odd-lots ('I')
    #    and derivatively priced ('4') from institutional Exchange.D block metrics.
    agg = aggregate_finra_trf_ratios(
        [
            # Valid institutional Exchange.D block: 500 * $120 = $60,000 >= $50,000
            SimpleNamespace(symbol="DELL", size=500, price=120.0, exchange="D", conditions=["@"]),
            # Excluded Exchange.D odd-lot ('I') even if size mocked >= 100
            SimpleNamespace(
                symbol="DELL", size=200, price=120.0, exchange="D", conditions=["@", "I"]
            ),
            # Excluded Exchange.D derivatively priced ('4') print
            SimpleNamespace(
                symbol="DELL", size=600, price=120.0, exchange="D", conditions=["@", "4"]
            ),
            # Lit ISO sweep ('F') on NASDAQ ('Q')
            SimpleNamespace(
                symbol="DELL", size=700, price=120.0, exchange="Q", conditions=["@", "F"]
            ),
        ]
    )
    dell_trf = agg["DELL"]
    assert dell_trf["total_volume"] == 2000.0
    assert dell_trf["darkpool_trf_ratio"] == pytest.approx(0.65)  # 1300 / 2000
    assert dell_trf["trf_round_lot_ratio"] == pytest.approx(0.25)  # only clean 500 / 2000
    assert dell_trf["trf_block_ratio"] == pytest.approx(0.25)
    assert dell_trf["trf_block_count"] == 1
    assert dell_trf["darkpool_block_count"] == 1
    assert dell_trf["trf_block_notional_usd"] == pytest.approx(60_000.0)
    assert dell_trf["trf_excluded_odd_lot_volume"] == pytest.approx(200.0)
    assert dell_trf["trf_excluded_deriv_volume"] == pytest.approx(600.0)
    assert dell_trf["lit_iso_sweep_ratio"] == pytest.approx(0.35)  # 700 / 2000
    assert dell_trf["lit_iso_sweep_count"] == 1

    # 2. Asset.borrow_status (zero easy_to_borrow deprecation access when borrow_status exists)
    #    + has_options & overnight_tradable extraction.
    class _StrictBorrowAsset:
        def __init__(self, sym: str, status: AssetBorrowStatus, attrs: list[str]) -> None:
            self.symbol = sym
            self.shortable = True
            self.borrow_status = status
            self.exchange = SimpleNamespace(value="NASDAQ")
            self.attributes = attrs

        @property
        def easy_to_borrow(self) -> bool:
            raise AssertionError(
                "Deprecated easy_to_borrow must not be touched when borrow_status is present"
            )

    class _StrictBorrowTrading:
        def get_asset(self, sym: str) -> _StrictBorrowAsset:
            if sym == "NVDA":
                return _StrictBorrowAsset(
                    "NVDA", AssetBorrowStatus.EASY_TO_BORROW, ["has_options", "overnight_tradable"]
                )
            return _StrictBorrowAsset("HTBX", AssetBorrowStatus.HARD_TO_BORROW, [])

    b_map = lookup_alpaca_paper_borrow(["NVDA", "HTBX"], _StrictBorrowTrading())
    assert b_map["NVDA"]["easy_to_borrow"] is True
    assert b_map["NVDA"]["short_fee_bps"] == 0.0
    assert b_map["NVDA"]["has_options"] is True
    assert b_map["NVDA"]["overnight_tradable"] is True
    assert b_map["HTBX"]["easy_to_borrow"] is False
    assert b_map["HTBX"]["short_fee_bps"] == 30.0
    assert b_map["HTBX"]["has_options"] is False

    # 3. Expanded MostActives(VOLUME/TRADES, top=100) + MarketMovers(top=50) + bounded cap
    #    + live Reg SHO Rule 201 SSR detection (-10% intraday low breach vs prior_close).
    now_utc = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)  # 11:00 ET RTH
    start_ts = now_utc - timedelta(minutes=20)
    screener_calls: list[tuple[str, int, Any]] = []

    class _ExpandedScreener:
        def get_most_actives(self, req: Any) -> SimpleNamespace:
            screener_calls.append(("most_actives", int(req.top), req.by))
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(
                        symbol=f"ACT{i:02d}",
                        price=50.0,
                        volume=1_000_000 + i * 1000,
                        trade_count=5000 + i,
                        percent_change=0.5,
                    )
                    for i in range(25)
                ]
            )

        def get_market_movers(self, req: Any) -> SimpleNamespace:
            screener_calls.append(("market_movers", int(req.top), None))
            return SimpleNamespace(
                gainers=[
                    SimpleNamespace(
                        symbol="PENNY", price=1.80, volume=80_000_000, percent_change=95.0
                    ),
                ],
                losers=[
                    SimpleNamespace(
                        symbol="CRSH", price=91.0, volume=10_000_000, percent_change=-9.0
                    ),
                ],
            )

    requested_bar_syms: list[str] = []

    class _SsrDataClient:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(req, "2026-10-14", {"CRSH": 100})

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            requested_bar_syms.extend(list(req.symbol_or_symbols))
            # Prior session close = 100.0; session low touches 89.50 (-10.5% -> SSR triggers!)
            prior_bar = SimpleNamespace(
                timestamp=datetime(2026, 10, 14, 19, 59, tzinfo=UTC),
                open=99.5,
                high=100.2,
                low=99.4,
                close=100.0,
                volume=50_000.0,
            )
            crsh_bars = [prior_bar] + [
                SimpleNamespace(
                    timestamp=start_ts + timedelta(minutes=i),
                    open=95.0 - i * 0.2,
                    high=95.2 - i * 0.2,
                    low=89.5 if i == 15 else 94.5 - i * 0.2,
                    close=91.0,
                    volume=300_000.0 if i >= 15 else 100_000.0,
                )
                for i in range(20)
            ]
            return SimpleNamespace(data={"CRSH": crsh_bars})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "CRSH": [
                        SimpleNamespace(
                            symbol="CRSH", size=600, price=91.0, exchange="D", conditions=["@"]
                        ),
                        SimpleNamespace(
                            symbol="CRSH", size=400, price=91.0, exchange="Q", conditions=["@", "F"]
                        ),
                    ]
                }
            )

    scanner = ExtremeMoverScanner(
        screener_client=_ExpandedScreener(),
        data_client=_SsrDataClient(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
        max_enrichment_candidates=10,
    )
    doc = scanner.scan(top_k=10, now_utc=now_utc)
    assert ("most_actives", 100, MostActivesBy.VOLUME) in screener_calls
    assert ("most_actives", 100, MostActivesBy.TRADES) in screener_calls
    assert ("market_movers", 50, None) in screener_calls
    assert "PENNY" not in requested_bar_syms  # sub-$10 screener noise pruned pre-enrichment
    assert doc["discovery_summary"]["enriched_candidates_count"] <= 10

    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert by_sym["CRSH"]["ssr_active"] is True
    assert by_sym["CRSH"]["trf_block_count"] == 1
    assert by_sym["CRSH"]["trf_block_notional_usd"] == pytest.approx(54_600.0)
    assert by_sym["CRSH"]["lit_iso_sweep_ratio"] == pytest.approx(0.4)
    assert by_sym["CRSH"]["darkpool_trf_source"] == "live_sip_trf_15m"
    assert by_sym["CRSH"]["darkpool_trf_as_of_utc"] is not None


def test_scanner_upgrade1_opra_uoa_gex_and_upgrade3_catalyst_corp_actions() -> None:
    from tier0_sota.live.scanner import (
        enrich_catalyst_and_corp_actions,
        enrich_opra_uoa_gex,
    )

    now_utc = datetime(2026, 11, 27, 4, 50, tzinfo=UTC)
    option_calls: list[str] = []

    class _FakeOptionClient:
        def get_option_chain(self, req: Any) -> dict[str, SimpleNamespace]:
            option_calls.append(req.underlying_symbol)
            if req.underlying_symbol == "FAIL":
                raise APIError("simulated opra timeout")
            return {
                "NVDA261204C00155000": SimpleNamespace(
                    greeks=SimpleNamespace(delta=0.26, gamma=0.02),
                    implied_volatility=0.55,
                    latest_trade=SimpleNamespace(size=20.0),
                ),
                "NVDA261204P00145000": SimpleNamespace(
                    greeks=SimpleNamespace(delta=-0.24, gamma=0.01),
                    implied_volatility=0.68,
                    latest_trade=SimpleNamespace(size=10.0),
                ),
            }

        def get_option_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "NVDA261204C00155000": [SimpleNamespace(volume=2400.0)],
                    "NVDA261204P00145000": [SimpleNamespace(volume=600.0)],
                }
            )

    class _FakeOptContractsTrading:
        def get_option_contracts(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                option_contracts=[
                    SimpleNamespace(
                        symbol="NVDA261204C00155000", type="call", open_interest="1000"
                    ),
                    SimpleNamespace(symbol="NVDA261204P00145000", type="put", open_interest="500"),
                ]
            )

    # Verify max_symbols cap, has_options filtering, exact UOA/GEX/25d-skew math, and fail-closed.
    opra = enrich_opra_uoa_gex(
        [
            {"symbol": "NOOPT", "last_price": 50.0, "has_options": False},
            {"symbol": "NVDA", "last_price": 150.0, "has_options": True},
            {"symbol": "FAIL", "last_price": 80.0, "has_options": True},
            {"symbol": "CAPPED", "last_price": 90.0, "has_options": True},
        ],
        option_client=_FakeOptionClient(),
        trading_client=_FakeOptContractsTrading(),
        now_utc=now_utc,
        max_symbols=2,
    )
    assert option_calls == ["NVDA", "FAIL"]  # NOOPT skipped, CAPPED bounded by max_symbols=2
    assert opra["NVDA"]["uoa_vol_oi_ratio"] == pytest.approx(2.0)  # (2400+600)/(1000+500)
    assert opra["NVDA"]["uoa_call_put_ratio"] == pytest.approx(4.0)  # 2400/600
    # GEX = (+0.02*1000 - 0.01*500) * 150^2 = 15 * 22500 = 337500.0
    assert opra["NVDA"]["net_dealer_gex_usd"] == pytest.approx(337_500.0)
    assert opra["NVDA"]["iv_skew_25d"] == pytest.approx(0.13)  # 0.68 - 0.55
    assert opra["NVDA"]["uoa_active"] is True
    assert opra["FAIL"]["uoa_active"] is False and opra["FAIL"]["uoa_vol_oi_ratio"] is None
    assert enrich_opra_uoa_gex([{"symbol": "NVDA", "last_price": 150.0}], option_client=None) == {}

    # Upgrade #3: NewsClient + CorporateActionsClient (priority split > dividend) + fail-closed.
    class _FakeNewsClient:
        def get_news(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "news": [
                        SimpleNamespace(
                            symbols=["DELL", "NVDA"],
                            created_at=datetime(2026, 11, 27, 1, 0, tzinfo=UTC),
                            source="fiscal.ai",
                        ),
                        SimpleNamespace(
                            symbols=["DELL"],
                            created_at=datetime(2026, 11, 27, 3, 15, tzinfo=UTC),
                            source="fiscal.ai",
                        ),
                    ]
                }
            )

    class _FakeCorpActionsClient:
        def get_corporate_actions(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "cash_dividends": [
                        SimpleNamespace(
                            symbol="SNDK",
                            corporate_action_type="cash_dividends",
                            ex_date=date(2026, 11, 28),
                        )
                    ],
                    "forward_splits": [
                        SimpleNamespace(
                            symbol="SNDK",
                            corporate_action_type="forward_splits",
                            ex_date=date(2026, 11, 25),
                        )
                    ],
                }
            )

    cat = enrich_catalyst_and_corp_actions(
        ["DELL", "SNDK", "NVDA"],
        news_client=_FakeNewsClient(),
        corp_actions_client=_FakeCorpActionsClient(),
        now_utc=now_utc,
    )
    assert cat["DELL"]["catalyst_news_24h_count"] == 2
    assert cat["DELL"]["latest_catalyst_utc"] == "2026-11-27T03:15:00+00:00"
    assert cat["DELL"]["latest_catalyst_source"] == "fiscal.ai"
    assert cat["DELL"]["corp_action_flag"] is None
    assert cat["SNDK"]["corp_action_flag"] == "FORWARD_SPLIT"  # prioritized over CASH_DIVIDEND
    assert cat["SNDK"]["corp_action_ex_date"] == "2026-11-25"
    assert cat["NVDA"]["catalyst_news_24h_count"] == 1

    class _BrokenNews:
        def get_news(self, _req: Any) -> Any:
            raise OSError("network offline")

    degraded = enrich_catalyst_and_corp_actions(
        ["DELL"], news_client=_BrokenNews(), corp_actions_client=None, now_utc=now_utc
    )
    assert degraded["DELL"]["catalyst_news_24h_count"] == 0
    assert degraded["DELL"]["latest_catalyst_utc"] is None


def test_scanner_early_categories_nvda_breakout_leader_pit_weights_and_bundle_1000rpm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta

    from tier0_sota.live.scanner import (
        DEFAULT_EARLY_MOVER_WEIGHTS,
        load_prewall_early_mover_weights,
    )

    # 1. Strict-FIT (<= 2026-10-01) calibrated weights loader: accepts <= 2026-10-01.
    valid_cal = tmp_path / "valid_cal.json"
    valid_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "calibrated_weights": {
                    "move_weight": 3.5,
                    "rvol_weight": 12.0,
                    "breakout_leader_bonus": 11.5,
                },
            }
        ),
        encoding="utf-8",
    )
    w_ok, meta_ok = load_prewall_early_mover_weights(valid_cal)
    assert meta_ok["manifest_loaded"] is True
    assert w_ok["move_weight"] == 3.5
    assert w_ok["breakout_leader_bonus"] == 11.5

    postwall_cal = tmp_path / "postwall_cal.json"
    postwall_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-11-23",
                "calibrated_weights": {"move_weight": 9.9},
            }
        ),
        encoding="utf-8",
    )
    w_rej, meta_rej = load_prewall_early_mover_weights(postwall_cal)
    assert meta_rej["manifest_loaded"] is False
    assert w_rej == DEFAULT_EARLY_MOVER_WEIGHTS
    assert "postwall" in meta_rej["rejected_reason"]

    # 2. Full-category scanner test: NVDA early Monday technical breakout leader (+2.1% < 3.5%
    #    extreme threshold, VWAP reclaim + opening-range breakout + 1.7x RVOL) + SUDDEN_VOLUME_SURGE
    #    + CRASH_HEDGE_INVERSE (SOXS) + flat AAPL still rejected.
    now_utc = datetime(2026, 10, 15, 14, 0, tzinfo=UTC)  # 10:00 ET RTH
    start_ts = now_utc - timedelta(minutes=15)

    nvda_breakout = [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=i),
            open=140.0 + i * 0.12,
            high=140.25 + i * 0.12,
            low=139.90 + i * 0.12,
            close=140.15 + i * 0.12,
            volume=100_000.0,
        )
        for i in range(10)
    ] + [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=10 + j),
            open=141.30 + j * 0.35,
            high=141.75 + j * 0.40,
            low=141.20 + j * 0.30,
            close=141.65 + j * 0.35,
            volume=170_000.0,
        )
        for j in range(5)
    ]
    surge_bars = [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=i),
            open=60.0 + i * 0.06,
            high=60.15 + i * 0.06,
            low=59.95 + i * 0.06,
            close=60.10 + i * 0.06,
            volume=280_000.0 if i >= 12 else 90_000.0,
        )
        for i in range(15)
    ]
    aapl_flat = [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=i),
            open=225.0,
            high=225.10,
            low=224.95,
            close=225.05,
            volume=50_000.0,
        )
        for i in range(15)
    ]

    class _CatScreener:
        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(
                        symbol="NVDA", price=143.05, volume=10_000_000, percent_change=2.1
                    ),
                    SimpleNamespace(
                        symbol="SRGE", price=60.94, volume=5_000_000, percent_change=1.6
                    ),
                    SimpleNamespace(
                        symbol="AAPL", price=225.05, volume=20_000_000, percent_change=0.1
                    ),
                ]
            )

        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _CatData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(
                req, "2026-10-14", {"NVDA": 140, "SRGE": 60, "AAPL": 225, "SOXL": 30, "SOXS": 30}
            )

        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "NVDA": nvda_breakout,
                    "SRGE": surge_bars,
                    "AAPL": aapl_flat,
                    **{
                        s: [_make_ts_bar(now_utc - timedelta(minutes=1), 30, 30, 100)]
                        for s in ("SOXL", "SOXS")
                    },
                }
            )

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    scanner = ExtremeMoverScanner(
        screener_client=_CatScreener(),
        data_client=_CatData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
        calibration_manifest_path=valid_cal,
    )
    doc = scanner.scan(top_k=15, now_utc=now_utc)
    assert doc["early_weights_calibration"]["manifest_loaded"] is True
    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert "AAPL" not in by_sym  # flat mega-cap rejected
    assert by_sym["NVDA"]["technical_breakout_leader"] is True
    assert by_sym["NVDA"]["potential_category"] == "TECHNICAL_BREAKOUT_LEADER"
    assert by_sym["NVDA"]["watch_tier"] == "TECHNICAL_BREAKOUT_LEADER"
    assert by_sym["NVDA"]["extreme_mover_eligible"] is False
    assert by_sym["SRGE"]["potential_category"] == "SUDDEN_VOLUME_SURGE"
    assert by_sym["SOXS"]["potential_category"] == "CRASH_HEDGE_INVERSE"
    assert by_sym["SOXL"]["potential_category"] == "PINNED_STANDBY"

    # 3. build_live_lane_preset_bundle preserves ALPACA_PAPER_1000 + lossless trailing + fast-sell
    #    non-noise reverse + 60s rapid re-entry metadata.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    bundle = build_live_lane_preset_bundle(doc)
    assert bundle["paper_only"] is True
    assert bundle["live_execution_enabled"] is False
    assert bundle["venue_profile"] == "ALPACA_PAPER_1000"
    assert bundle["alpaca_per_lane_max_rpm"] == 1000
    b_by_sym = {r["symbol"]: r for r in bundle["top_potential_symbols"]}
    assert b_by_sym["NVDA"]["potential_category"] == "TECHNICAL_BREAKOUT_LEADER"
    assert b_by_sym["NVDA"]["entry_hold_reason"] == "TECHNICAL_BREAKOUT_EARLY_BUILDUP"
    assert b_by_sym["NVDA"]["venue_profile"] == "ALPACA_PAPER_1000"
    assert b_by_sym["NVDA"]["auto_reverse_flatten_first"] is True
    assert b_by_sym["NVDA"]["auto_reentry"] is True
    assert b_by_sym["NVDA"]["reentry_cooldown_secs"] == 60
    assert b_by_sym["NVDA"]["fast_sell_non_noise_reverse_trigger"] < b_by_sym["NVDA"]["last_price"]
    assert (
        b_by_sym["NVDA"]["lossless_trailing"]["be_plus_fee_price"] > b_by_sym["NVDA"]["last_price"]
    )


def test_phase4_auto_adoption_premarket_nvda_synthetic_trailing_climax_reverse_and_1000rpm_reentry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta

    from alpaca.trading.requests import StopOrderRequest

    from tier0_sota.live.runner import reconcile_staged_tv_presets_for_engine

    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")

    class _AdoptBroker(_FakeTradingClient):
        def __init__(self, positions: list[SimpleNamespace] | None = None) -> None:
            super().__init__()
            self.identity = uuid4()
            self.positions = list(positions or [])
            self.canceled: list[str] = []

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self) -> list[SimpleNamespace]:
            return list(self.positions)

        def get_open_position(self, symbol: str) -> SimpleNamespace:
            for pos in self.positions:
                if pos.symbol == symbol:
                    return pos
            raise APIError(
                "missing", http_error=SimpleNamespace(response=SimpleNamespace(status_code=404))
            )

        def get_orders(self, _req: object = None) -> list[SimpleNamespace]:
            return []

        def get_order_by_client_id(self, _cid: str) -> SimpleNamespace:
            raise APIError(
                "missing", http_error=SimpleNamespace(response=SimpleNamespace(status_code=404))
            )

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled.append(order_id)
            if order_id in self.confirmed:
                self.confirmed[order_id].status = SimpleNamespace(value="canceled")

        def get_order_by_id(self, order_id: str, *_args: object) -> SimpleNamespace:
            if order_id in self.confirmed:
                return self.confirmed[order_id]
            return SimpleNamespace(
                id=order_id,
                symbol="",
                side=SimpleNamespace(value="sell"),
                status=SimpleNamespace(value="new"),
                stop_price=None,
                replaced_by=None,
                filled_qty="0",
            )

        def submit_order(self, req: object) -> SimpleNamespace:
            oid = f"adopt-ord-{len(self.orders) + 1}"
            self.orders.append(req)
            rec = SimpleNamespace(
                id=oid,
                symbol=getattr(req, "symbol", ""),
                side=getattr(req, "side", SimpleNamespace(value="sell")),
                status=SimpleNamespace(value="new"),
                stop_price=str(getattr(req, "stop_price", "")),
                replaced_by=None,
                filled_qty="0",
            )
            self.confirmed[oid] = rec
            return rec

    # 1. Premarket NVDA manual/half-auto position auto-adopted with 35bp synthetic trailing.
    pre_dir = tmp_path / "premarket_adopt"
    nvda_pos = SimpleNamespace(
        symbol="NVDA",
        qty="10",
        qty_available="10",
        side="long",
        avg_entry_price="140.00",
        current_price="140.00",
    )
    brokers = {
        "ALPACA_PA1": _AdoptBroker([nvda_pos]),
        "ALPACA_PA2": _AdoptBroker([]),
        "ALPACA_PA3": _AdoptBroker([]),
    }
    farm = PaperFarmCoordinator(pre_dir, alpaca_clients=brokers)
    guards: dict[str, Guard] = {}
    pre_now = datetime(2026, 11, 23, 12, 15, tzinfo=UTC)  # Monday 07:15 ET PRE_MARKET
    adopted = execution.adopt_unmanaged_broker_positions(
        farm,
        guards,
        session="PRE_MARKET",
        movers_by_symbol={
            "NVDA": {
                "natr_pct": 0.018,
                "potential_category": "PREMARKET_EARLY_IGNITION",
                "spread_bps": 6,
            }
        },
        now_utc=pre_now,
    )
    assert len(adopted) == 1
    guard = guards["NVDA"]
    assert guard.adopted_external is True
    assert guard.execution_mechanism == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    assert Decimal("0") < guard.non_noise_min_trail_pct <= Decimal("0.0150")
    init_loss_pct = (Decimal("140.00") - guard.initial) / Decimal("140.00")
    assert Decimal("0") < init_loss_pct <= Decimal("0.0150")
    assert guard.stop == guard.initial
    assert farm.symbol_lock.snapshot()["NVDA"] == "ALPACA_PA1"
    # No broker STOP_MARKET submitted outside RTH; supervised 35bp collared stop persisted instead.
    assert len(brokers["ALPACA_PA1"].orders) == 0
    assert guard.client_id in farm.lanes["ALPACA_PA1"].supervised_stops
    sup = farm.lanes["ALPACA_PA1"].supervised_stops[guard.client_id]
    assert sup.collar_bps == Decimal("35")
    assert sup.protective_stop_mode == "COLLARED_STOP_LIMIT_SUPERVISED"
    with duckdb.connect(str(farm.lanes["ALPACA_PA1"].duckdb_path), read_only=True) as db:
        row = db.execute(
            "SELECT origin, adopted_external, initial_stop FROM paper_entry_decisions "
            "WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone()
        sup_cnt = db.execute("SELECT COUNT(*) FROM paper_supervised_stops").fetchone()
    assert row == ("ADOPTED_EXTERNAL_POSITION", True, guard.initial)
    assert sup_cnt == (1,)

    # Idempotent restart recovery via restore_guards preserves adopted guard without 404.
    restored = execution.restore_guards(
        farm, {"ALPACA_PA1": {"NVDA": nvda_pos}, "ALPACA_PA2": {}, "ALPACA_PA3": {}}
    )
    assert "NVDA" in restored and restored["NVDA"].adopted_external is True
    assert restored["NVDA"].stop == guard.stop

    # 2. Monotonic favorable tick trailing + noise immunity + fast-sell + peak-climax reverse.
    prev_stop = guard.stop
    for px in ("140.80", "142.50", "145.60"):
        guard.on_price(Decimal(px), "PRE_MARKET")
        assert guard.stop >= prev_stop
        prev_stop = guard.stop
    assert guard.peak_favorable_px == Decimal("145.60")
    assert guard.fast_sell_armed is True
    assert guard.peak_reverse_armed is True  # +4.0% >= +2.5R on 1.50% stop (+3.75%)
    assert guard.stop > Decimal("144.00")

    # Tiny noise pullback (< non_noise_min_trail_pct) must NOT widen stop or falsely trigger exit.
    peak_stop = guard.stop
    guard.on_price(Decimal("145.30"), "PRE_MARKET")
    assert guard.stop == peak_stop
    assert guard.triggered is False
    assert len(brokers["ALPACA_PA1"].orders) == 0

    # Genuine non-noise reversal breaches stop -> immediate 35bp collared extended-hours fast-sell
    # + peak-climax reverse candidate + 60s 1000rpm rapid re-entry cooldown!
    guard.on_price(Decimal("144.50"), "PRE_MARKET")
    assert guard.triggered is True
    assert len(brokers["ALPACA_PA1"].orders) == 1
    exit_ord = brokers["ALPACA_PA1"].orders[0]
    assert isinstance(exit_ord, LimitOrderRequest)
    assert exit_ord.extended_hours is True
    assert exit_ord.qty == 10.0
    # 144.50 * (1 - 0.0035) = 143.99425 -> Rule-612 floor = 143.99
    assert exit_ord.limit_price == pytest.approx(143.99)
    assert farm.lanes["ALPACA_PA1"].counters["fast_sells"] >= 1
    assert farm.lanes["ALPACA_PA1"].counters["reverses"] >= 1
    assert guard.reverse_candidate is not None
    assert guard.reverse_candidate["policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
    assert guard.reverse_candidate["reverse_symbol"] == "NVDA"
    assert guard.reverse_candidate["reverse_side"] == "SHORT"
    assert guard.reverse_candidate["reverse_origin"] == "DIRECT_SHORT_ETB"
    assert guard.reverse_candidate["fallback_inverse_symbol"] in ("NVDS", "SOXS")
    assert guard.reverse_candidate["flatten_first"] is True
    assert guard.reentry_eligible_after_utc is not None
    eligible_dt = datetime.fromisoformat(guard.reentry_eligible_after_utc)
    assert guard.is_rapid_reentry_ready(eligible_dt - timedelta(seconds=10)) is False
    assert guard.is_rapid_reentry_ready(eligible_dt + timedelta(seconds=1)) is True
    snap = guard.to_position_snapshot("PRE_MARKET")
    assert snap["adopted_external"] is True
    assert snap["execution_mechanism"] == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    assert snap["rapid_reentry_rpm_budget"] == 900
    assert snap["peak_reverse_armed"] is True

    # 3. RTH unmanaged adoption attaches native StopOrderRequest; OVERNIGHT climax routes SOXS.
    rth_dir = tmp_path / "rth_adopt"
    rth_pos = SimpleNamespace(
        symbol="AMD",
        qty="5",
        qty_available="5",
        side="long",
        avg_entry_price="150.00",
        current_price="150.00",
    )
    rth_brokers = {
        "ALPACA_PA1": _AdoptBroker([]),
        "ALPACA_PA2": _AdoptBroker([rth_pos]),
        "ALPACA_PA3": _AdoptBroker([]),
    }
    rth_farm = PaperFarmCoordinator(rth_dir, alpaca_clients=rth_brokers)
    rth_guards: dict[str, Guard] = {}
    execution.adopt_unmanaged_broker_positions(rth_farm, rth_guards, session="RTH")
    assert "AMD" in rth_guards
    assert rth_guards["AMD"].execution_mechanism == "NATIVE_BROKER_STOP_MARKET_RATCHET"
    assert len(rth_brokers["ALPACA_PA2"].orders) == 1
    assert isinstance(rth_brokers["ALPACA_PA2"].orders[0], StopOrderRequest)
    assert rth_guards["AMD"].child is not None

    ovn_cand = rth_guards["AMD"].flatten_first_climax_reverse(Decimal("156.00"), "OVERNIGHT")
    assert ovn_cand["reverse_symbol"] == "SOXS"
    assert ovn_cand["reverse_side"] == "LONG"
    assert ovn_cand["reverse_origin"] == "INVERSE_HEDGE_SOXS"
    assert rth_guards["AMD"].execution_mechanism == "SYNTHETIC_BOATS_COLLARED_LIMIT"

    # 4. E2E run_execution auto-adopts manual premarket NVDA + subscribes SIP/BOATS + exports
    #    status, coordination manifest, Prometheus, and unitless OTel metrics!
    e2e_dir = tmp_path / "e2e_adopt"
    e2e_dir.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    e2e_brokers = {
        "ALPACA_PA1": _AdoptBroker([nvda_pos]),
        "ALPACA_PA2": _AdoptBroker([]),
        "ALPACA_PA3": _AdoptBroker([]),
    }
    e2e_farm = PaperFarmCoordinator(e2e_dir, alpaca_clients=e2e_brokers)
    subscribed_by_feed: dict[str, set[str]] = {"sip": set(), "boats": set()}

    class _AdoptStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.ready = threading.Event()

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.callback = callback
            subscribed_by_feed[self.feed.value].update(symbols)
            if "NVDA" in symbols:
                self.ready.set()

        def run(self) -> None:
            assert self.ready.wait(15)
            if self.feed.value == "sip":
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="NVDA", price=145.60, timestamp=datetime.now(UTC))
                    )
                )
                stop_evt.set()
            assert stop_evt.wait(15)

        def stop(self) -> None:
            stop_evt.set()

    now_iso = datetime.now(UTC).isoformat()
    (e2e_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({"generated_at_utc": now_iso, "macro_regime": {"regime": 1}, "entries": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _d: e2e_farm)
    monkeypatch.setattr(execution, "StockDataStream", _AdoptStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=SimpleNamespace()),
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "PRE_MARKET")
    execution.run_execution(e2e_dir, stop=stop_evt)

    assert "NVDA" in subscribed_by_feed["sip"] and "NVDA" in subscribed_by_feed["boats"]
    status_doc = json.loads(
        (e2e_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert status_doc["adopted_external_positions_count"] == 1
    assert status_doc["synthetic_offhours_trailed_count"] == 1
    assert status_doc["peak_reverse_armed_count"] == 1
    assert status_doc["rapid_reentry_ready_count"] == 1
    assert status_doc["active_positions"][0]["non_noise_min_trail_pct"] > 0
    assert (
        status_doc["active_positions"][0]["execution_mechanism"]
        == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    )

    coord_doc = reconcile_staged_tv_presets_for_engine(
        e2e_dir, e2e_farm, "PRE_MARKET", tca_allows_entry=True
    )
    assert coord_doc["adopted_external_positions_count"] == 1
    assert coord_doc["synthetic_offhours_trailed_count"] == 1
    assert coord_doc["peak_reverse_armed_count"] == 1
    assert coord_doc["rapid_reentry_ready_count"] == 1

    prom_path = e2e_dir / "paper_farm_metrics.prom"
    perf = aggregate_paper_farm_performance(e2e_dir, prom_output_path=prom_path)
    tel = record_paper_farm_telemetry(perf, prom_output_path=prom_path)
    for prom_name in (
        "tier0_paper_farm_adopted_external_positions_count",
        "tier0_paper_farm_synthetic_offhours_trailed_count",
        "tier0_paper_farm_peak_reverse_armed_count",
        "tier0_paper_farm_rapid_reentry_ready_count",
    ):
        assert prom_name in tel["prometheus_text"]
    assert {
        "tier0.paper_farm.adopted_external_positions_count",
        "tier0.paper_farm.synthetic_offhours_trailed_count",
        "tier0.paper_farm.peak_reverse_armed_count",
        "tier0.paper_farm.rapid_reentry_ready_count",
    } <= set(tel["otel_metric_names"])


def test_per_symbol_24x5_presets_zero_latency_tv_adoption_and_1000rpm_autoreverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from datetime import timedelta

    from alpaca.trading.requests import TrailingStopOrderRequest

    from tier0_sota.live.paper_farm import (
        SESSIONS_24X5,
        build_alpaca_rth_trailing_stop_request,
        build_symbol_24x5_session_presets,
        compute_symbol_min_trailing_pct,
    )
    from tier0_sota.live.scanner import (
        ExtremeMoverScanner,
        build_live_lane_preset_bundle,
        load_extreme_mover_calibration,
    )

    # 1. Strict-FIT (<= 2026-10-01) historical calibration manifest (weights + min_trailing_pct).
    cal_path = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    cal_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.historical-extreme-mover-calibration.v1",
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "calibrated_weights": {"move_weight": 2.4, "rvol_weight": 11.5},
                "per_symbol_min_trailing_pct": {"NVDA": 0.0055, "OVERSIZED": 0.09},
            }
        ),
        encoding="utf-8",
    )
    w_ok, sym_trails, cal_meta = load_extreme_mover_calibration(cal_path)
    assert cal_meta["manifest_loaded"] is True
    assert cal_meta["calibrated_symbols_count"] == 1
    assert w_ok["move_weight"] == 2.4 and sym_trails == {"NVDA": 0.0055}

    # Native upstream alpaca-py RTH TrailingStopOrderRequest bounded strictly <= 2.00%.
    ts_req = build_alpaca_rth_trailing_stop_request(
        symbol="NVDA", qty=10, side="LONG", trail_percent=Decimal("0.55"), client_order_id="ts-1"
    )
    assert isinstance(ts_req, TrailingStopOrderRequest)
    assert ts_req.symbol == "NVDA" and ts_req.trail_percent == 0.55
    assert ts_req.extended_hours is False
    with pytest.raises(ValueError, match="outside"):
        build_alpaca_rth_trailing_stop_request(
            symbol="NVDA", qty=10, side="LONG", trail_percent=Decimal("2.50"), client_order_id="x"
        )

    # 2. All 4 sessions (PRE_MARKET/RTH/AFTER_HOURS/OVERNIGHT) per-symbol lossless presets.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    nvda_presets = build_symbol_24x5_session_presets(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        natr_pct=Decimal("0.018"),
        calibrated_min_trailing_pct=Decimal("0.0055"),
    )
    assert tuple(nvda_presets.keys()) == SESSIONS_24X5
    assert nvda_presets["RTH"]["order_mode"] == "STOP_MARKET"
    assert nvda_presets["RTH"]["native_trailing_supported"] is True
    assert nvda_presets["RTH"]["alpaca_order_request"] == "TrailingStopOrderRequest"
    assert nvda_presets["RTH"]["nautilus_order_type"] == "TrailingStopMarketOrder"
    assert nvda_presets["RTH"]["extended_hours"] is False and nvda_presets["RTH"]["collar_bps"] == 0
    assert nvda_presets["RTH"]["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert nvda_presets["RTH"]["alpaca_max_rpm"] == 1000
    assert nvda_presets["RTH"]["alpaca_entry_modify_rpm_budget"] == 900
    assert nvda_presets["RTH"]["alpaca_exit_reserve_rpm"] == 100
    assert nvda_presets["RTH"]["ibkr_max_rpm"] == 3000
    for ext_sess, exp_collar in (("PRE_MARKET", 35.0), ("AFTER_HOURS", 35.0), ("OVERNIGHT", 50.0)):
        sp = nvda_presets[ext_sess]
        assert sp["order_mode"] == "STOP_LIMIT"
        assert sp["native_trailing_supported"] is False
        assert sp["extended_hours"] is True and sp["outside_rth"] is True
        assert sp["synthetic_stop_ratchet"] is True
        assert sp["collar_bps"] == exp_collar
        assert sp["stop_limit_price"] is not None
        assert 0.0 < sp["min_trailing_pct"] <= sp["initial_max_loss_pct"] <= 0.02
        assert sp["fast_sell_non_noise_reverse_trigger"] < sp["entry_limit_price"]

    nvda_short_presets = build_symbol_24x5_session_presets(
        symbol="NVDA", side="SHORT", ref_price=Decimal("140.00"), natr_pct=Decimal("0.018")
    )
    assert nvda_short_presets["OVERNIGHT"]["alpaca_overnight_short_supported"] is False
    assert nvda_short_presets["OVERNIGHT"]["overnight_short_route"] == (
        "IBKR_PAPER_4002_OR_INVERSE_ETF_NVDS"
    )

    # Single-stock inverse routing for NVDA (NVDS/NVD) & ETB direct short.
    etb_meta = {"shortable": True, "easy_to_borrow": True, "borrow_source": "alpaca_paper_asset"}
    assert select_short_or_inverse_fallback(
        "NVDA", market_regime=-1, borrow_meta=etb_meta, session="RTH"
    ) == ("NVDA", "SHORT", "DIRECT_SHORT_ETB")
    assert select_short_or_inverse_fallback(
        "NVDA", market_regime=-1, borrow_meta=etb_meta, session="OVERNIGHT"
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")
    assert select_short_or_inverse_fallback(
        "NVDA",
        market_regime=0,
        borrow_meta={"peak_confirmed": True, "inverse_hedge_symbol": "NVD"},
        session="OVERNIGHT",
    ) == ("NVD", "LONG", "INVERSE_HEDGE_NVD")
    assert select_short_or_inverse_fallback(
        "NVDS", market_regime=-1, borrow_meta=None, session="OVERNIGHT"
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")

    # 3. Scanner + Preset Bundle emit calibrated_category, technicals, early_detection & 4 sessions.
    pre_now = datetime(2026, 10, 15, 12, 30, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    start_ts = pre_now - timedelta(minutes=16)
    pre_bars = [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=i),
            open=135.0 + i * 0.25,
            high=135.40 + i * 0.25,
            low=134.90 + i * 0.25,
            close=135.30 + i * 0.25,
            volume=180_000.0 if i >= 12 else 60_000.0,
        )
        for i in range(16)
    ]

    class _PreScreener:
        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(
                        symbol="NVDA", price=139.05, volume=8_000_000, percent_change=4.2
                    )
                ]
            )

        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _PreData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(req, "2026-10-14", {"NVDA": 133.44})

        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={"NVDA": pre_bars})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    sc = ExtremeMoverScanner(
        screener_client=_PreScreener(),
        data_client=_PreData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
        calibration_manifest_path=cal_path,
    )
    scan_doc = sc.scan(top_k=10, now_utc=pre_now)
    nvda_entry = next(e for e in scan_doc["entries"] if e["symbol"] == "NVDA")
    assert nvda_entry["calibrated_category"] == "PREMARKET_CATALYST_LEADER"
    assert nvda_entry["min_trailing_pct"] == 0.0055
    assert nvda_entry["technicals"]["vwap"] is not None
    assert nvda_entry["technicals"]["above_vwap"] is True
    assert nvda_entry["early_detection"]["session"] == "PRE_MARKET"
    assert set(nvda_entry["session_order_presets"]) == set(SESSIONS_24X5)

    bundle = build_live_lane_preset_bundle(scan_doc)
    b_nvda = next(r for r in bundle["top_potential_symbols"] if r["symbol"] == "NVDA")
    assert b_nvda["calibrated_category"] == "PREMARKET_CATALYST_LEADER"
    assert b_nvda["min_trailing_pct"] == 0.0055
    assert b_nvda["lossless_trailing"]["min_trailing_pct"] == 0.0055
    assert b_nvda["lossless_trailing"]["synthetic_stop_ratchet"] is True
    assert set(b_nvda["session_order_presets"]) == set(SESSIONS_24X5)
    assert compute_symbol_min_trailing_pct(
        price=Decimal("139.05"),
        natr_pct=Decimal("0.018"),
        session="PRE_MARKET",
        calibrated_min_trailing_pct=Decimal("0.0055"),
    ) == Decimal("0.005500")

    # 4. Restored live guard infers lock_tier >= 1 (fixes TQQQ 48.56 -> 48.83 tier=0 bug)
    #    & cross-session transition + climax auto-reverse NVDA -> NVDS in OVERNIGHT.
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path / "farm_guard", alpaca_clients=clients)
    pa3 = farm.lanes["ALPACA_PA3"]
    tqqq_parent = SimpleNamespace(
        id="tqqq-live-1",
        status=SimpleNamespace(value="filled"),
        filled_qty="1",
        filled_avg_price="48.56",
        legs=[],
        submitted_at=pre_now,
    )
    tqqq_guard = execution.Guard(
        lane=pa3,
        client_id="noesis-tv-c20975fc3b300caf",
        symbol="TQQQ",
        side="LONG",
        initial=Decimal("48.32"),
        stop=Decimal("48.83"),
        natr=Decimal("0.0009"),
        entered_session="OVERNIGHT",
        triggered=False,
        parent=tqqq_parent,
        adopted_external=True,
    )
    assert tqqq_guard.lock_tier >= 2
    snap_ovn = tqqq_guard.to_position_snapshot("OVERNIGHT")
    assert snap_ovn["lock_tier"] >= 2 and snap_ovn["min_trailing_pct"] > 0
    snap_rth = tqqq_guard.to_position_snapshot("RTH")
    assert snap_rth["active_session"] == "RTH" and snap_rth["order_mode"] == "STOP_MARKET"

    # Climax auto-reverse on NVDA in OVERNIGHT routes to NVDS with 60s rapid re-entry cooldown.
    nvda_parent = SimpleNamespace(
        id="nvda-ovn-1",
        status=SimpleNamespace(value="filled"),
        filled_qty="5",
        filled_avg_price="140.00",
        legs=[],
        submitted_at=pre_now,
    )
    nvda_guard = execution.Guard(
        lane=farm.lanes["ALPACA_PA1"],
        client_id="noesis-tv-nvda0001",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("138.60"),
        stop=Decimal("138.60"),
        natr=Decimal("0.018"),
        entered_session="OVERNIGHT",
        triggered=False,
        parent=nvda_parent,
        adopted_external=True,
    )
    monkeypatch.setattr(nvda_guard, "save", lambda: None)
    nvda_guard.last_exit_check = time.monotonic()  # prevent live broker cancel in unit assertion
    rev_cand = nvda_guard.flatten_first_climax_reverse(
        Decimal("145.50"), "OVERNIGHT", now_utc=pre_now
    )
    assert rev_cand["reverse_symbol"] == "NVDS"
    assert rev_cand["reverse_side"] == "LONG"
    assert rev_cand["reverse_origin"] == "INVERSE_HEDGE_NVDS"
    assert rev_cand["flatten_first"] is True
    assert nvda_guard.is_rapid_reentry_ready(now_utc=pre_now + timedelta(seconds=9)) is False
    assert nvda_guard.is_rapid_reentry_ready(now_utc=pre_now + timedelta(seconds=10)) is True

    # 5. Zero-latency TV half-auto adoption while run_execution() is ALREADY running on
    #    an unchanged scan_generation!
    live_dir = tmp_path / "zero_latency_adopt"
    live_dir.mkdir(parents=True, exist_ok=True)
    rth_now = datetime(2026, 11, 25, 15, 0, tzinfo=UTC)
    staged = _stage_sample_tv_preset(
        live_dir,
        staged_at=rth_now,
        symbol="NVDA",
        side="BUY",
        session="RTH",
        trigger_price=140.00,
        stop_price=137.30,
        natr_pct=0.025,
        trailing_schedule="baseline",
        order_type="STOP_MARKET",
        limit_collar_bps=0.0,
        rvol=3.5,
    )

    class _AdoptBroker(_TvConfirmBroker):
        def __init__(self) -> None:
            super().__init__()
            self.identity = uuid4()
            self._by_cid: dict[str, SimpleNamespace] = {}
            self._by_id: dict[str, SimpleNamespace] = {}
            self._positions: list[SimpleNamespace] = []

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self) -> list[SimpleNamespace]:
            return list(self._positions)

        def get_orders(self, _req: object = None) -> list[SimpleNamespace]:
            return []

        def submit_order(self, req: Any) -> SimpleNamespace:
            self.orders.append(req)
            oid = f"ord-tv-{len(self.orders)}"
            stop_px = (
                str(req.stop_loss.stop_price)
                if getattr(req, "stop_loss", None) is not None
                else "137.20"
            )
            child = SimpleNamespace(
                id=f"child-{oid}",
                symbol=req.symbol,
                side=SimpleNamespace(value="sell"),
                status=SimpleNamespace(value="new"),
                stop_price=stop_px,
                replaced_by=None,
                filled_qty="0",
            )
            parent_o = SimpleNamespace(
                id=oid,
                client_order_id=req.client_order_id,
                symbol=req.symbol,
                status=SimpleNamespace(value="filled"),
                filled_qty=str(req.qty),
                filled_avg_price=str(req.limit_price),
                legs=[child],
                submitted_at=rth_now,
            )
            self._by_cid[str(req.client_order_id)] = parent_o
            self._by_id[oid] = parent_o
            self._by_id[child.id] = child
            self._positions.append(
                SimpleNamespace(
                    symbol=req.symbol,
                    qty=str(req.qty),
                    qty_available=str(req.qty),
                    avg_entry_price=str(req.limit_price),
                    current_price=str(req.limit_price),
                    side="long",
                )
            )
            return parent_o

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            return self._by_cid[cid]

        def get_order_by_id(self, order_id: str, *args: object) -> SimpleNamespace:
            return self._by_id[order_id]

    adopt_brokers = {acct: _AdoptBroker() for acct in ALPACA_LANE_PROFILES}
    adopt_farm = PaperFarmCoordinator(live_dir, alpaca_clients=adopt_brokers)

    class _AdoptQuotes:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, SimpleNamespace]:
            return {"NVDA": SimpleNamespace(bid_price=139.98, ask_price=140.02, timestamp=rth_now)}

    stop_ev = threading.Event()
    tv_submitted = threading.Event()
    nvda_subscribed = threading.Event()
    initial_refresh = threading.Event()
    supervisor_wait = execution.wait
    ticks = 0

    def wait_for_tick(*args: Any, **kwargs: Any) -> Any:
        nonlocal ticks
        ticks += 1
        if ticks == 2:  # The first refresh has returned; no ledger edits during its snapshot.
            initial_refresh.set()
        return supervisor_wait(*args, **kwargs)

    monkeypatch.setattr(execution, "wait", wait_for_tick)

    class _AdoptStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            if "NVDA" in symbols:
                nvda_subscribed.set()

        def unsubscribe_trades(self, *symbols: str) -> None:
            pass

        def run(self) -> None:
            if self.feed.value == "sip":
                assert initial_refresh.wait(10), "supervisor never completed initial refresh"
                if not tv_submitted.is_set():
                    tv_submitted.set()
                    receipt = execution.submit_confirmed_tv_preset_paper(
                        live_dir,
                        now_utc=rth_now,
                        alert_id=str(staged["alert_id"]),
                        qty=1,
                        dry_run=False,
                    )
                    assert receipt["submitted"] is True
                    assert receipt["min_trailing_pct"] > 0
                    assert set(receipt["session_order_presets"]) == set(SESSIONS_24X5)
                assert nvda_subscribed.wait(10)
                stop_ev.set()
            assert stop_ev.wait(12)

        def stop(self) -> None:
            stop_ev.set()

    (live_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "macro_regime": {"regime": 1},
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: adopt_farm)
    monkeypatch.setattr(execution, "StockDataStream", _AdoptStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=_AdoptQuotes()),
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")
    execution.run_execution(live_dir, stop=stop_ev)
    assert nvda_subscribed.is_set()
    exec_doc = json.loads(
        (live_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert "NVDA" in exec_doc["managed_symbols"]
    assert exec_doc["active_positions_count"] == 1
    assert exec_doc["active_positions"][0]["adopted_external"] is True
    assert exec_doc["active_positions"][0]["venue_profile"] == "ALPACA_PAPER_1000"
    assert exec_doc["venue_order_handles"]["combined_max_rpm"] == 6000


def test_ibkr_health_verifies_du_paper_equity_and_refuses_live_accounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.live import runner

    adapter = IbkrPaperAdapter(tmp_path)

    # 1. TCP unreachable -> skips probe, persists ready=False & equity=None
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "0")
    called = False

    def _should_not_call(**_kw: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    assert runner.ibkr_health(adapter, probe_fn=_should_not_call) is False
    assert called is False
    doc = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc["tcp_reachable"] is False
    assert doc["ready"] is False
    assert doc["equity"] is None

    # 2. TCP reachable + authenticated DU* paper account -> persists ready=True + equity, no raw ID
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "1")
    assert (
        runner.ibkr_health(
            adapter,
            probe_fn=lambda **_kw: {
                "authenticated": True,
                "all_du_paper_accounts": True,
                "equity": 992879.41,
                "redacted_account": "DU***",
            },
        )
        is True
    )
    raw_manifest = adapter.status_path.read_text(encoding="utf-8")
    doc = json.loads(raw_manifest)
    assert doc["tcp_reachable"] is True
    assert doc["ready"] is True
    assert doc["equity"] == 992879.41
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert "IBKR_DU_4002" in raw_manifest

    # 3. Fail-closed on any non-DU live account (probe or validator)
    with pytest.raises(PermissionError, match="non-DU"):
        runner.ibkr_health(
            adapter,
            probe_fn=lambda **_kw: {
                "authenticated": True,
                "all_du_paper_accounts": False,
                "equity": 500000.0,
            },
        )
    doc_refused = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_refused["ready"] is False
    assert doc_refused["equity"] is None

    live_code = "U" + "9998887"
    with pytest.raises(PermissionError, match="non-DU"):
        runner._validate_paper_du_account(live_code)
    du_code = "DU" + "ALPHA01"
    assert runner._validate_paper_du_account(f"INTERACTIVE_BROKERS-{du_code}") == du_code

    # 4. TCP reachable but login unverified / probe timeout -> tcp_reachable=True, ready=False
    assert (
        runner.ibkr_health(
            adapter,
            probe_fn=lambda **_kw: {
                "authenticated": False,
                "all_du_paper_accounts": False,
                "equity": None,
                "reason": "balance_timeout",
            },
        )
        is True
    )
    doc_unverified = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_unverified["tcp_reachable"] is True
    assert doc_unverified["ready"] is False
    assert doc_unverified["equity"] is None


def test_ibkr_account_resolver_refuses_live_env_and_non_simulated_dialog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tier0_sota.live import runner

    live_acct = "U" + "7654321"
    monkeypatch.setenv("IBKR_ACCOUNT_ID", live_acct)
    with pytest.raises(PermissionError, match="non-DU"):
        runner._resolve_ibkr_paper_account_id()

    paper_acct = "DU" + "BETA002"
    monkeypatch.setenv("IBKR_ACCOUNT_ID", paper_acct)
    assert runner._resolve_ibkr_paper_account_id() == paper_acct

    monkeypatch.delenv("IBKR_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("TWS_ACCOUNT", raising=False)
    monkeypatch.setattr(runner.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=(
                f"IBC: detected dialog entitled: {live_acct} "
                "Trader Workstation Configuration; event=Opened\n"
            ),
            stderr="",
        ),
    )
    with pytest.raises(PermissionError, match="Simulated Trading"):
        runner._resolve_ibkr_paper_account_id()

    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=(
                f"IBC: detected dialog entitled: {paper_acct} "
                "Trader Workstation Configuration (Simulated Trading); event=Closed\n"
            ),
            stderr="",
        ),
    )
    assert runner._resolve_ibkr_paper_account_id() == paper_acct


def test_supervised_exit_repegs_stuck_pending_new_cross_session_and_out_of_market_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bounded collared-exit re-peg recovers stuck cross-session/unmarketable off-hours exits."""
    from datetime import timedelta

    from alpaca.common.exceptions import APIError

    from tier0_sota import engine
    from tier0_sota.live import execution

    class _RepegBroker:
        def __init__(self) -> None:
            self.orders_by_cid: dict[str, SimpleNamespace] = {}
            self.orders_by_id: dict[str, SimpleNamespace] = {}
            self.cancelled_ids: list[str] = []
            self.submitted_reqs: list[Any] = []
            self.qty_available = "0"
            self.parent = SimpleNamespace(
                id="73862bbd-parent",
                status=SimpleNamespace(value="filled"),
                filled_qty="1",
                filled_avg_price="48.56",
                legs=[],
            )

        def register_order(self, order: SimpleNamespace) -> None:
            self.orders_by_cid[order.client_order_id] = order
            self.orders_by_id[order.id] = order

        def get_order_by_id(self, order_id: str, *_a: Any, **_kw: Any) -> SimpleNamespace:
            if order_id == self.parent.id:
                return self.parent
            if order_id in self.orders_by_id:
                return self.orders_by_id[order_id]
            raise APIError(
                '{"message":"not found"}',
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

        def get_order_by_client_id(self, client_order_id: str) -> SimpleNamespace:
            if client_order_id in self.orders_by_cid:
                return self.orders_by_cid[client_order_id]
            raise APIError(
                '{"message":"not found"}',
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

        def cancel_order_by_id(self, order_id: str) -> None:
            self.cancelled_ids.append(order_id)
            if order_id in self.orders_by_id:
                self.orders_by_id[order_id].status = SimpleNamespace(value="canceled")
                self.qty_available = "1"

        def get_open_position(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                qty="1",
                qty_available=self.qty_available,
                avg_entry_price="48.56",
                current_price="48.79",
                side="long",
            )

        def submit_order(self, req: Any) -> SimpleNamespace:
            self.submitted_reqs.append(req)
            ord_obj = SimpleNamespace(
                id=f"ord-{len(self.submitted_reqs)}",
                client_order_id=req.client_order_id,
                symbol=req.symbol,
                side=req.side,
                status=SimpleNamespace(value="new"),
                limit_price=str(req.limit_price),
                extended_hours=req.extended_hours,
                filled_qty="0",
                created_at=datetime.now(UTC),
                replaced_by=None,
            )
            self.register_order(ord_obj)
            self.qty_available = "0"
            return ord_obj

    broker = _RepegBroker()
    # Live failure mode: OVERNIGHT pending_new SELL LIMIT stuck into PRE_MARKET (05:15Z -> 10:57Z)
    overnight_created = datetime(2026, 11, 27, 5, 15, 6, tzinfo=UTC)
    stuck_exit = SimpleNamespace(
        id="66e1f8aa-stuck",
        client_order_id="exit-73862bbd-parent",
        symbol="TQQQ",
        side=SimpleNamespace(value="sell"),
        status=SimpleNamespace(value="pending_new"),
        limit_price="48.61",
        extended_hours=True,
        filled_qty="0",
        created_at=overnight_created,
        replaced_by=None,
    )
    broker.register_order(stuck_exit)

    clients: dict[str, Any] = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    clients["ALPACA_PA3"] = broker
    farm = PaperFarmCoordinator(tmp_path / "repeg_farm", alpaca_clients=clients)
    pa3 = farm.lanes["ALPACA_PA3"]
    guard = execution.Guard(
        lane=pa3,
        client_id="noesis-tv-tqqq-repeg",
        symbol="TQQQ",
        side="LONG",
        initial=Decimal("48.32"),
        stop=Decimal("48.83"),
        natr=Decimal("0.0009"),
        entered_session="OVERNIGHT",
        triggered=True,
        parent=broker.parent,
    )
    monkeypatch.setattr(guard, "save", lambda: None)

    # Tick 1 (PRE_MARKET): cancels stuck cross-session pending_new exit
    guard.last_exit_check = 0.0
    guard.on_price(Decimal("48.79"), "PRE_MARKET")
    assert broker.cancelled_ids == ["66e1f8aa-stuck"]
    assert guard.exit_repeg_count == 1
    assert guard.last_exit_repeg_reason == "CROSS_SESSION_OVERNIGHT_TO_PRE_MARKET"
    assert pa3.counters["exit_repegs"] == 1
    assert len(broker.submitted_reqs) == 0

    # Tick 2 (PRE_MARKET after cancel settles): submits collared attempt -1 exit
    guard.last_exit_check = 0.0
    guard.on_price(Decimal("48.79"), "PRE_MARKET")
    assert len(broker.submitted_reqs) == 1
    req1 = broker.submitted_reqs[0]
    assert req1.client_order_id == "exit-73862bbd-parent-1"
    assert req1.extended_hours is True
    _, sched = engine.select_pooled_trailing_schedule(guard.natr)
    pm_prof = engine.get_session_protection_profile("PRE_MARKET", sched)
    expected_limit_1 = engine.compute_collared_limit_price(
        Decimal("48.79"), "LONG", pm_prof.limit_collar_pct
    )
    assert Decimal(str(req1.limit_price)) == expected_limit_1

    # Fresh resting order that is still marketable (price >= limit) is NOT churned
    broker.orders_by_cid["exit-73862bbd-parent-1"].created_at = datetime(
        2026, 11, 27, 10, 50, 0, tzinfo=UTC
    )
    guard.last_exit_check = 0.0
    guard.on_price(Decimal("48.80"), "PRE_MARKET")
    assert len(broker.cancelled_ids) == 1

    # Same-session resting order that becomes stale & out-of-market (price < limit, age >= 15s)
    # cancels and re-pegs cleanly within the PRE_MARKET 35 bps collar.
    now_pm = datetime(2026, 11, 27, 10, 55, 0, tzinfo=UTC)
    should_cancel, reason = execution._should_cancel_stale_exit_for_repeg(
        SimpleNamespace(
            status=SimpleNamespace(value="new"),
            limit_price="48.61",
            extended_hours=True,
            created_at=now_pm - timedelta(seconds=20),
        ),
        side="LONG",
        price=Decimal("48.20"),
        target_limit=engine.compute_collared_limit_price(
            Decimal("48.20"), "LONG", pm_prof.limit_collar_pct
        ),
        session="PRE_MARKET",
        now_utc=now_pm,
    )
    assert should_cancel is True
    assert reason == "OUT_OF_MARKET_COLLAR_REPEG"

    # Pending-cancel orders are NEVER double-cancelled
    should_cancel_pc, _ = execution._should_cancel_stale_exit_for_repeg(
        SimpleNamespace(
            status=SimpleNamespace(value="pending_cancel"),
            limit_price="48.61",
            extended_hours=True,
            created_at=overnight_created,
        ),
        side="LONG",
        price=Decimal("48.20"),
        target_limit=Decimal("48.03"),
        session="PRE_MARKET",
        now_utc=now_pm,
    )
    assert should_cancel_pc is False

    # Snapshot and supervisor merge preserve exit_repeg_count and reason
    snap = guard.to_position_snapshot("PRE_MARKET")
    assert snap["exit_repeg_count"] == 1
    assert snap["last_exit_repeg_reason"] == "CROSS_SESSION_OVERNIGHT_TO_PRE_MARKET"
    fresh_guard = execution.Guard(
        lane=pa3,
        client_id="noesis-tv-tqqq-repeg",
        symbol="TQQQ",
        side="LONG",
        initial=Decimal("48.32"),
        stop=Decimal("48.83"),
        natr=Decimal("0.0009"),
        entered_session="OVERNIGHT",
        triggered=True,
        parent=broker.parent,
    )
    merged = execution._merge_guard_runtime_state(fresh_guard, guard)
    assert merged.exit_repeg_count == 1
    assert merged.last_exit_repeg_reason == "CROSS_SESSION_OVERNIGHT_TO_PRE_MARKET"

    # Hard retry cap: exhausted MAX_SUPERVISED_EXIT_ATTEMPTS refuses unbounded churn
    for idx in range(execution.MAX_SUPERVISED_EXIT_ATTEMPTS):
        cid = "exit-73862bbd-parent" if idx == 0 else f"exit-73862bbd-parent-{idx}"
        broker.register_order(
            SimpleNamespace(
                id=f"cap-{idx}",
                client_order_id=cid,
                symbol="TQQQ",
                side=SimpleNamespace(value="sell"),
                status=SimpleNamespace(value="canceled"),
                limit_price="48.61",
                extended_hours=True,
                filled_qty="0",
                created_at=overnight_created,
                replaced_by=None,
            )
        )
    submits_before_cap = len(broker.submitted_reqs)
    guard.last_exit_check = 0.0
    guard.on_price(Decimal("48.20"), "PRE_MARKET")
    assert len(broker.submitted_reqs) == submits_before_cap


def test_opposing_inverse_pair_guard_blocks_tqqq_sqqq_and_soxl_soxs_until_flattened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simultaneous opposing leveraged/inverse ETF pairs are refused fail-closed until flattened."""
    from tier0_sota.live import execution

    # 1. Pure conflict detection across canonical opposing inverse families
    assert execution.find_opposing_inverse_pair_conflict(
        "SQQQ", "LONG", {"TQQQ": ("LONG", "ALPACA_PA3")}
    ) == {
        "symbol": "SQQQ",
        "side": "LONG",
        "opposing_symbol": "TQQQ",
        "opposing_side": "LONG",
        "opposing_owner": "ALPACA_PA3",
    }
    assert (
        execution.find_opposing_inverse_pair_conflict(
            "SOXS", "LONG", {"SOXL": ("LONG", "ALPACA_PA2")}
        )
        is not None
    )
    assert (
        execution.find_opposing_inverse_pair_conflict(
            "NVDS", "LONG", {"NVDA": ("LONG", "ALPACA_PA1")}
        )
        is not None
    )
    assert (
        execution.find_opposing_inverse_pair_conflict(
            "SPXS", "LONG", {"UPRO": ("LONG", "ALPACA_PA1")}
        )
        is not None
    )
    assert (
        execution.find_opposing_inverse_pair_conflict(
            "SQQQ", "LONG", {"AAPL": ("LONG", "ALPACA_PA1")}
        )
        is None
    )
    assert execution.find_opposing_inverse_pair_conflict("SQQQ", "LONG", {}) is None

    for qty in ("NaN", "abc", None, "5", "0"):
        positions = {"PA1": {"TQQQ": SimpleNamespace(symbol="TQQQ", qty=qty, side="long")}}
        farm: Any = SimpleNamespace(lanes={}, symbol_lock=SimpleNamespace(snapshot=dict))
        active = execution._collect_open_symbol_sides(farm, positions=positions)
        assert active == ({} if qty == "0" else {"TQQQ": ("LONG", "PA1")})
        assert execution.find_opposing_inverse_pair_conflict("SOXS", "LONG", active) is None

    # 2. End-to-end TV half-auto confirmation blocks SQQQ LONG while TQQQ LONG is open on PA3,
    #    then succeeds cleanly once TQQQ is flattened.
    live_dir = tmp_path / "opposing_tv_guard"
    live_dir.mkdir(parents=True, exist_ok=True)
    pm_now = datetime(2026, 10, 15, 12, 30, 0, tzinfo=UTC)  # 08:30 ET PRE_MARKET
    staged = _stage_sample_tv_preset(
        live_dir,
        staged_at=pm_now,
        symbol="SQQQ",
        side="BUY",
        session="PRE_MARKET",
        trigger_price=45.78,
        stop_price=45.21,
        natr_pct=0.015,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_LIMIT",
        limit_collar_bps=35.0,
        rvol=2.8,
    )

    open_positions_state: dict[str, dict[str, Any]] = {
        "ALPACA_PA3": {
            "TQQQ": SimpleNamespace(
                symbol="TQQQ",
                qty="1",
                side="long",
                avg_entry_price="48.56",
                current_price="48.79",
            )
        }
    }

    class _CountingBroker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__(shortable=True, etb=True)
            self.submitted: list[Any] = []

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                tradable=True,
                shortable=True,
                easy_to_borrow=True,
                attributes=["overnight_tradable"],
            )

        def submit_order(self, req: Any) -> SimpleNamespace:
            self.submitted.append(req)
            return super().submit_order(req)

    brokers = {acct: _CountingBroker() for acct in ALPACA_LANE_PROFILES}
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _d: True)
    monkeypatch.setattr(
        execution,
        "PaperFarmCoordinator",
        lambda mdir: PaperFarmCoordinator(mdir, alpaca_clients=brokers),
    )

    def _fake_refresh(
        farm: PaperFarmCoordinator,
        _now: datetime,
        _sess: str,
        **_kw: Any,
    ) -> dict[str, dict[str, Any]]:
        for acct, pos_map in open_positions_state.items():
            for s in pos_map:
                farm.symbol_lock.try_claim(s, acct)
        return open_positions_state

    monkeypatch.setattr(execution, "refresh_accounts", _fake_refresh)
    quote_obj = SimpleNamespace(bid_price=45.76, ask_price=45.80, timestamp=pm_now)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        classmethod(
            lambda _cls: SimpleNamespace(
                data_client=SimpleNamespace(get_stock_latest_quote=lambda _req: {"SQQQ": quote_obj})
            )
        ),
    )

    # Blocked in both dry_run=True and dry_run=False while TQQQ LONG is open on ALPACA_PA3
    for dry in (True, False):
        with pytest.raises(PermissionError, match="OpposingInversePairGuard.*TQQQ"):
            execution.submit_confirmed_tv_preset_paper(
                live_dir, alert_id=str(staged["alert_id"]), qty=1, dry_run=dry, now_utc=pm_now
            )
    assert all(len(b.submitted) == 0 for b in brokers.values())

    # Flatten TQQQ first -> SQQQ LONG preview now succeeds cleanly
    open_positions_state.clear()
    res = execution.submit_confirmed_tv_preset_paper(
        live_dir, alert_id=str(staged["alert_id"]), qty=1, dry_run=True, now_utc=pm_now
    )
    assert res["ok"] is True
    assert res["would_submit"] is True
    assert res["symbol"] == "SQQQ"
    assert res["side"] == "LONG"
    assert res["paper_only"] is True
    assert res["live_execution_enabled"] is False


def test_ibkr_health_dedicated_client_id_account_id_and_fail_closed_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify client_id!=99, <=4s timeout, DU* account_id persistence, and zero silent errors."""
    from tier0_sota.live import runner

    assert runner._IBKR_HEALTH_CLIENT_ID != 99
    assert 0 < runner._IBKR_HEALTH_TIMEOUT_SECS <= 4.0

    adapter = IbkrPaperAdapter(tmp_path)

    # 1. Refuses non-4002 port, paper_only=False, or live_execution_enabled=True
    from typing import cast

    for bad_adapter in (
        SimpleNamespace(port=7497, paper_only=True, live_execution_enabled=False),
        SimpleNamespace(port=4002, paper_only=False, live_execution_enabled=False),
        SimpleNamespace(port=4002, paper_only=True, live_execution_enabled=True),
    ):
        with pytest.raises(PermissionError, match="4002"):
            runner.ibkr_health(cast(IbkrPaperAdapter, bad_adapter))

    # 2. Works with IBKR_PAPER_TCP_REACHABLE unset when probe connects & returns DU* + equity
    monkeypatch.delenv("IBKR_PAPER_TCP_REACHABLE", raising=False)
    seen_kwargs: dict[str, Any] = {}

    def _ok_probe(**kw: Any) -> dict[str, Any]:
        seen_kwargs.update(kw)
        return {
            "authenticated": True,
            "all_du_paper_accounts": True,
            "account_id": "DU" + "T999001",
            "equity": 992868.91,
            "tcp_reachable": True,
        }

    assert runner.ibkr_health(adapter, probe_fn=_ok_probe) is True
    assert seen_kwargs["client_id"] == runner._IBKR_HEALTH_CLIENT_ID
    assert seen_kwargs["timeout_secs"] <= 4.0
    doc_ok = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_ok["ready"] is True
    assert doc_ok["tcp_reachable"] is True
    assert doc_ok["account_id"] == "DU" + "T999001"
    assert doc_ok["equity"] == 992868.91
    assert doc_ok["probe_error"] is None
    assert doc_ok["probe_client_id"] == runner._IBKR_HEALTH_CLIENT_ID

    # 3. Non-DU account_id refused fail-closed even if all_du_paper_accounts was True
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "1")
    with pytest.raises(PermissionError, match="non-DU"):
        runner.ibkr_health(
            adapter,
            probe_fn=lambda **_kw: {
                "authenticated": True,
                "all_du_paper_accounts": True,
                "account_id": "U" + "1234567",
                "equity": 500000.0,
            },
        )
    doc_bad_acct = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_bad_acct["ready"] is False
    assert doc_bad_acct["equity"] is None
    assert doc_bad_acct["account_id"] is None
    assert "PermissionError" in str(doc_bad_acct["probe_error"])

    # 4. Probe exception is NOT silent: persisted in probe_error with fail-closed ready=False
    def _boom(**_kw: Any) -> dict[str, Any]:
        raise RuntimeError("gateway_socket_reset")

    assert runner.ibkr_health(adapter, probe_fn=_boom) is True
    doc_err = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_err["ready"] is False
    assert doc_err["equity"] is None
    assert doc_err["account_id"] is None
    assert "RuntimeError: gateway_socket_reset" in str(doc_err["probe_error"])

    # 5. Docker logs account resolver reads full container logs (no --tail 400 truncation)
    monkeypatch.delenv("IBKR_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("TWS_ACCOUNT", raising=False)
    monkeypatch.setattr(runner.shutil, "which", lambda _name: "/usr/bin/docker")
    recorded_cmd: list[str] = []

    def _fake_docker_logs(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        recorded_cmd[:] = list(cmd)
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "IBC: detected dialog entitled: "
                + ("DU" + "T999001")
                + " Trader Workstation Configuration (Simulated Trading); event=Opened\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(runner.subprocess, "run", _fake_docker_logs)
    assert runner._resolve_ibkr_paper_account_id() == "DU" + "T999001"
    assert "--tail" not in recorded_cmd


def test_performance_manifest_1000rpm_open_positions_and_restore_settle_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 1000rpm/6000rpm perf telemetry, open_positions_count sync, and fresh-fill settle."""
    from datetime import timedelta

    from tier0_sota.live import execution, runner

    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")

    class _PosBroker(_FakeTradingClient):
        def __init__(self, positions: list[SimpleNamespace]) -> None:
            super().__init__()
            self.identity = uuid4()
            self._positions = positions

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="118432.04",
                last_equity="118500.00",
            )

        def get_all_positions(self) -> list[SimpleNamespace]:
            return list(self._positions)

        def get_orders(self, _req: object) -> list[SimpleNamespace]:
            return []

        def get(self, _path: str, _params: dict[str, str]) -> list[dict[str, str]]:
            return []

    pa3_pos = [
        SimpleNamespace(
            symbol="SQQQ",
            qty="1",
            qty_available="1",
            avg_entry_price="45.78",
            current_price="45.91",
            side="long",
        ),
        SimpleNamespace(
            symbol="TQQQ",
            qty="1",
            qty_available="0",
            avg_entry_price="48.56",
            current_price="48.79",
            side="long",
        ),
    ]
    brokers = {
        "ALPACA_PA1": _PosBroker([]),
        "ALPACA_PA2": _PosBroker([]),
        "ALPACA_PA3": _PosBroker(pa3_pos),
    }
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)
    now = datetime.now(UTC)
    runner.refresh_accounts(farm, now, "PRE_MARKET", publish=True, data_client=SimpleNamespace())
    pa3_status = json.loads(farm.lanes["ALPACA_PA3"].status_path.read_text(encoding="utf-8"))
    assert pa3_status["open_positions_count"] == 2
    assert pa3_status["venue_profile"] == "ALPACA_PAPER_1000"
    assert pa3_status["rate_budget_max_rpm"] == 1000

    # Write live IBKR DU verified status and live 1000rpm supervising execution status
    runner._persist_ibkr_health_status(
        farm.ibkr,
        gateway_ready=True,
        tcp_reachable=True,
        equity=992868.91,
        account_id="DU" + "T999001",
    )
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "status": "SUPERVISING",
                "active_session": "PRE_MARKET",
                "entry_fault": False,
                "active_positions": [
                    {
                        "symbol": "SQQQ",
                        "account": "ALPACA_PA3",
                        "venue_profile": "ALPACA_PAPER_1000",
                    },
                    {
                        "symbol": "TQQQ",
                        "account": "ALPACA_PA3",
                        "venue_profile": "ALPACA_PAPER_1000",
                    },
                ],
                "venue_order_handles": farm.venue_order_handles(session="PRE_MARKET"),
            }
        ),
        encoding="utf-8",
    )
    perf = aggregate_paper_farm_performance(tmp_path)
    assert perf["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert perf["combined_max_rpm"] == 6000
    assert len(perf["active_trailed_positions"]) == 2
    assert perf["summary"]["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert perf["summary"]["combined_max_rpm"] == 6000
    assert perf["summary"]["open_positions_count"] == 2
    assert perf["summary"]["ibkr_gateway_ready"] is True
    assert perf["per_lane"]["ALPACA_PA3"]["open_positions_count"] == 2
    assert perf["per_lane"]["ALPACA_PA3"]["open_positions"] == ["SQQQ", "TQQQ"]
    assert perf["per_lane"]["IBKR_DU_4002"]["ready"] is True
    assert perf["per_lane"]["IBKR_DU_4002"]["account_id"] == "DU" + "T999001"
    # Honest: PA1/PA2/PA3 have 0 worker_fills -> paper_live_deployed stays False with blockers
    assert perf["paper_live_deployed"] is False
    assert any("ALPACA_PA1:worker_fills=0" in b for b in perf["paper_live_deployed_blockers"])

    # Freshly filled TV/worker entry (<10s old) is not prematurely closed if positions lag
    pa1 = farm.lanes["ALPACA_PA1"]
    fresh_parent = SimpleNamespace(
        id="ord-fresh-1",
        client_order_id="noesis-tv-fresh123",
        symbol="NVDA",
        status=SimpleNamespace(value="filled"),
        filled_qty="1",
        filled_avg_price="140.00",
        filled_at=now - timedelta(seconds=1),
        submitted_at=now - timedelta(seconds=2),
        legs=[],
    )
    with duckdb.connect(str(pa1.duckdb_path)) as db:
        from tier0_sota.live.paper_farm import _ensure_entry_decisions_table

        _ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
            "annual_rate,prior_close,initial_stop,natr_pct) "
            "VALUES ('noesis-tv-fresh123','NVDA','LONG',140,140,'PRE_MARKET',"
            "'TV_HALF_AUTO_CONFIRMED',0,NULL,138,0.015)"
        )
    pa1.trading_client.get_order_by_client_id = lambda _cid: fresh_parent  # type: ignore[attr-defined]
    pa1.trading_client.get_order_by_id = lambda _oid, *_a: fresh_parent  # type: ignore[assignment]
    restored = execution.restore_guards(
        farm, {"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}}
    )
    assert "NVDA" in restored
    with duckdb.connect(str(pa1.duckdb_path), read_only=True) as db:
        closed_val = db.execute(
            "SELECT closed_at FROM paper_entry_decisions WHERE client_order_id='noesis-tv-fresh123'"
        ).fetchone()
    assert closed_val == (None,)


def test_performance_momentum_trailing_and_combined_equity_telemetry(tmp_path: Path) -> None:
    pack_dir = tmp_path / "tv_sota_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(UTC).isoformat()

    # 1. All 4 accounts (PA1..PA3 + IBKR_DU_4002) totaling ~$2.01M combined equity.
    lane_equities = {
        "ALPACA_PA1": ("L1_ORB_BURST", 802069.43),
        "ALPACA_PA2": ("L2_STRUCTURAL_TREND", 99275.57),
        "ALPACA_PA3": ("L3_AVWAP_TIGHT_LOCK", 118432.07),
        "IBKR_DU_4002": ("IBKR_SMART_24X5", 992887.04),
    }
    for acct, (lid, eq) in lane_equities.items():
        (tmp_path / f"{acct.lower()}_live_automation_status.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": now_iso,
                    "account_alias": acct,
                    "lane_id": lid,
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "ready": True,
                    "equity": eq,
                    "daily_drawdown_pct": 0.0,
                    "breaker_tripped": False,
                }
            ),
            encoding="utf-8",
        )

    # 2. Live movers with ignition + darkpool + parabolic climax reversal categories.
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_iso,
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "entries": [
                    {
                        "symbol": "NVDA",
                        "calibrated_category": "PREMARKET_CATALYST_LEADER",
                        "session": "PRE_MARKET",
                        "score": 88.5,
                        "rvol_normalized": 4.2,
                        "darkpool_trf_ratio": 0.48,
                        "peak_confirmed": False,
                        "extreme_mover_eligible": True,
                    },
                    {
                        "symbol": "SQQQ",
                        "calibrated_category": "SUDDEN_VOLUME_IGNITION",
                        "session": "PRE_MARKET",
                        "score": 61.2,
                        "rvol_normalized": 2.9,
                        "darkpool_trf_ratio": 0.31,
                        "peak_confirmed": False,
                        "extreme_mover_eligible": False,
                    },
                    {
                        "symbol": "MSTR",
                        "calibrated_category": "PARABOLIC_CLIMAX_SHORT_REVERSAL",
                        "session": "PRE_MARKET",
                        "score": 74.0,
                        "rvol_normalized": 5.1,
                        "darkpool_trf_ratio": None,
                        "peak_confirmed": True,
                        "extreme_mover_eligible": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 3. Active trailed positions with profit lock tier + fast sell armed.
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "status": "SUPERVISING",
                "active_session": "PRE_MARKET",
                "paper_only": True,
                "live_execution_enabled": False,
                "active_positions": [
                    {
                        "symbol": "SQQQ",
                        "account": "ALPACA_PA3",
                        "active_session": "PRE_MARKET",
                        "order_mode": "STOP_LIMIT",
                        "lock_tier": 2,
                        "fast_sell_armed": True,
                        "client_order_id": "noesis-tv-exec111122223333",
                    },
                    {
                        "symbol": "SOXL",
                        "account": "ALPACA_PA1",
                        "active_session": "PRE_MARKET",
                        "order_mode": "STOP_LIMIT",
                        "lock_tier": 0,
                        "fast_sell_armed": False,
                        "client_order_id": "noesis-scan-soxl",
                    },
                ],
                "rate_budget_live_rpm": {
                    "window_secs": 60,
                    "alpaca_used_rpm_60s": 14,
                    "alpaca_max_rpm": 3000,
                    "alpaca_exit_reserve_rpm": 300,
                    "alpaca_utilization_pct": 0.47,
                    "per_account": {
                        "ALPACA_PA1": {
                            "used_rpm_60s": 5,
                            "max_rpm": 1000,
                            "utilization_pct": 0.5,
                        },
                        "ALPACA_PA2": {
                            "used_rpm_60s": 3,
                            "max_rpm": 1000,
                            "utilization_pct": 0.3,
                        },
                        "ALPACA_PA3": {
                            "used_rpm_60s": 6,
                            "max_rpm": 1000,
                            "utilization_pct": 0.6,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # 4. Staged presets: 1 active PRE_MARKET + 3 stale (executed, cross-session, missing profile).
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "semi_auto_confirmed": False,
                "presets": [
                    {
                        "alert_id": "aaaa1111bbbb2222",
                        "symbol": "NVDA",
                        "session": "PRE_MARKET",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "exec111122223333",
                        "symbol": "SQQQ",
                        "session": "PRE_MARKET",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "old0111122223333",
                        "symbol": "MSTR",
                        "session": "OVERNIGHT",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "semi_auto_confirmed": False,
                    },
                    {
                        "alert_id": "none111122223333",
                        "symbol": "TQQQ",
                        "session": "PRE_MARKET",
                        "venue_profile": None,
                        "semi_auto_confirmed": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    complete_pack(pack_dir)
    prom_path = tmp_path / "paper_farm_metrics.prom"
    perf = aggregate_paper_farm_performance(tmp_path, prom_output_path=prom_path)
    assert perf["summary"]["combined_equity_usd"] == pytest.approx(2_012_664.11, rel=1e-6)
    tv = perf["tv_half_auto"]
    assert tv["momentum_ignition_count"] == 2
    assert tv["momentum_climax_reversal_count"] == 1
    assert tv["staged_alert_active_count"] == 1
    assert tv["staged_alert_stale_count"] == 3

    tel = record_paper_farm_telemetry(perf, prom_output_path=prom_path)
    prom_text = tel["prometheus_text"]
    for expected_prom in (
        "tier0_paper_farm_combined_equity_usd 2.01266411e+06",
        (
            'tier0_momentum_top_score{calibrated_category="PREMARKET_CATALYST_LEADER",'
            'session="PRE_MARKET",symbol="NVDA"} 88.5'
        ),
        'tier0_momentum_rvol{session="PRE_MARKET",symbol="NVDA"} 4.2',
        'tier0_momentum_darkpool_trf_ratio{symbol="NVDA"} 0.48',
        "tier0_momentum_ignition_count 2.0",
        "tier0_momentum_climax_reversal_count 1.0",
        (
            'tier0_position_profit_lock_tier{account="ALPACA_PA3",order_mode="STOP_LIMIT",'
            'session="PRE_MARKET",symbol="SQQQ"} 2.0'
        ),
        'tier0_position_fast_sell_armed{account="ALPACA_PA3",symbol="SQQQ"} 1.0',
        'tier0_position_fast_sell_armed{account="ALPACA_PA1",symbol="SOXL"} 0.0',
        "tier0_staged_alert_active_count 1.0",
        "tier0_staged_alert_stale_count 3.0",
        'tier0_paper_farm_live_used_rpm_60s{account="ALPACA_PA1"} 5.0',
        'tier0_paper_farm_live_used_rpm_60s{account="ALPACA_PA2"} 3.0',
        'tier0_paper_farm_live_used_rpm_60s{account="ALPACA_PA3"} 6.0',
        'tier0_paper_farm_live_used_rpm_60s{account="IBKR_DU_4002"} 0.0',
        'tier0_paper_farm_live_rpm_utilization_pct{account="ALPACA_PA1"} 0.5',
        'tier0_paper_farm_live_rpm_utilization_pct{account="ALPACA_PA3"} 0.6',
    ):
        assert expected_prom in prom_text

    assert perf["summary"]["alpaca_used_rpm_60s"] == 14
    assert perf["summary"]["alpaca_rpm_utilization_pct"] == pytest.approx(0.47)
    assert perf["per_lane"]["ALPACA_PA3"]["live_used_rpm_60s"] == 6
    assert perf["per_lane"]["ALPACA_PA3"]["live_rpm_utilization_pct"] == pytest.approx(0.6)

    expected_otel = {
        "tier0.paper_farm.combined_equity_usd",
        "tier0.paper_farm.combined_tca_mean_is_bps",
        "tier0.paper_farm.combined_tca_p95_is_bps",
        "tier0.paper_farm.combined_tca_borrow_fee_usd",
        "tier0.paper_farm.live_used_rpm_60s",
        "tier0.paper_farm.live_rpm_utilization_pct",
        "tier0.momentum.top_score",
        "tier0.momentum.rvol",
        "tier0.momentum.darkpool_trf_ratio",
        "tier0.momentum.ignition_count",
        "tier0.momentum.climax_reversal_count",
        "tier0.position.profit_lock_tier",
        "tier0.position.fast_sell_armed",
        "tier0.staged_alert.active_count",
        "tier0.staged_alert.stale_count",
    }
    assert expected_otel <= set(tel["otel_metric_names"])


def test_confirm_tv_alert_optional_account_lane_target_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Optional --account targets ALPACA_PA1..PA3 fail-closed without relaxing safety invariants."""
    import sys

    from tier0_sota.live import runner

    # Track TIER0_ALPACA_RPM in monkeypatch before runner.main() mutates os.environ.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "200")
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)

    pre_now = datetime(2026, 10, 15, 11, 30, tzinfo=UTC)  # 07:30 ET PRE_MARKET
    sqqq = _stage_sample_tv_preset(
        tmp_path,
        staged_at=pre_now,
        symbol="SQQQ",
        side="BUY",
        session="PRE_MARKET",
        trigger_price=46.50,
        stop_price=45.92,
        natr_pct=0.012,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_LIMIT",
        limit_collar_bps=35.0,
        rvol=2.1,
    )
    soxs = _stage_sample_tv_preset(
        tmp_path,
        staged_at=pre_now,
        symbol="SOXS",
        side="BUY",
        session="PRE_MARKET",
        trigger_price=54.80,
        stop_price=54.12,
        natr_pct=0.012,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_LIMIT",
        limit_collar_bps=35.0,
        rvol=2.0,
    )

    brokers = {acct: _TvConfirmBroker() for acct in ALPACA_LANE_PROFILES}
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(
        execution,
        "PaperFarmCoordinator",
        lambda mdir: PaperFarmCoordinator(mdir, alpaca_clients=brokers),
    )

    class _PreQuotes:
        def get_stock_latest_quote(self, req: object) -> dict[str, SimpleNamespace]:
            sym = str(getattr(req, "symbol_or_symbols", ""))
            px_map = {"SQQQ": (46.48, 46.52), "SOXS": (54.78, 54.82)}
            bid_px, ask_px = px_map[sym]
            return {sym: SimpleNamespace(bid_price=bid_px, ask_price=ask_px, timestamp=pre_now)}

    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=_PreQuotes()),
    )

    class _FixedPreNow:
        @staticmethod
        def now(tz: object = None) -> datetime:
            return pre_now

    monkeypatch.setattr(execution, "datetime", _FixedPreNow)

    # Default INVERSE_HEDGE routing selects ALPACA_PA3 (unchanged).
    default_preview = execution.submit_confirmed_tv_preset_paper(
        tmp_path, alert_id=str(sqqq["alert_id"]), qty=1, dry_run=True, now_utc=pre_now
    )
    assert default_preview["lane_account"] == "ALPACA_PA3"

    # CLI --account ALPACA_PA1 routes SQQQ to ALPACA_PA1.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--confirm-tv-alert",
            str(sqqq["alert_id"]),
            "--manifest-dir",
            str(tmp_path),
            "--account",
            "alpaca_pa1",
            "--alpaca-rpm",
            "ALPACA_PAPER_1000",
            "--dry-run",
        ],
    )
    runner.main()
    pa1_receipt = json.loads(capsys.readouterr().out)
    assert pa1_receipt["ok"] is True and pa1_receipt["dry_run"] is True
    assert pa1_receipt["paper_only"] is True and pa1_receipt["live_execution_enabled"] is False
    assert pa1_receipt["qty"] == 1 and pa1_receipt["symbol"] == "SQQQ"
    assert pa1_receipt["lane_account"] == "ALPACA_PA1"
    assert pa1_receipt["lane_id"] == "L1_ORB_BURST"
    assert pa1_receipt["venue_profile"] == "ALPACA_PAPER_1000"

    # CLI --account ALPACA_PA2 routes SOXS to ALPACA_PA2.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--confirm-tv-alert",
            str(soxs["alert_id"]),
            "--manifest-dir",
            str(tmp_path),
            "--account",
            "ALPACA_PA2",
            "--alpaca-rpm",
            "ALPACA_PAPER_1000",
            "--dry-run",
        ],
    )
    runner.main()
    pa2_receipt = json.loads(capsys.readouterr().out)
    assert pa2_receipt["ok"] is True and pa2_receipt["dry_run"] is True
    assert pa2_receipt["paper_only"] is True and pa2_receipt["live_execution_enabled"] is False
    assert pa2_receipt["qty"] == 1 and pa2_receipt["symbol"] == "SOXS"
    assert pa2_receipt["lane_account"] == "ALPACA_PA2"
    assert pa2_receipt["lane_id"] == "L2_STRUCTURAL_TREND"

    # Fail-closed refusal on live/non-Alpaca/unknown account targets (both CLI & direct API).
    for bad_acct in ("ALPACA_LIVE", "IBKR_DU_4002", "LIVE_ACCOUNT", ""):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "runner",
                "--confirm-tv-alert",
                str(sqqq["alert_id"]),
                "--manifest-dir",
                str(tmp_path),
                "--account",
                bad_acct,
                "--dry-run",
            ],
        )
        with pytest.raises(PermissionError, match="Refused non-paper or unknown Alpaca lane"):
            runner.main()
        with pytest.raises(PermissionError, match="Refused non-paper or unknown Alpaca lane"):
            execution.submit_confirmed_tv_preset_paper(
                tmp_path,
                alert_id=str(sqqq["alert_id"]),
                qty=1,
                dry_run=True,
                now_utc=pre_now,
                target_account=bad_acct,
            )

    # Fail-closed refusal when --account is passed without --confirm-tv-alert.
    monkeypatch.setattr(
        sys,
        "argv",
        ["runner", "--observe", "--manifest-dir", str(tmp_path), "--account", "ALPACA_PA1"],
    )
    with pytest.raises(ValueError, match="--account is only supported with --confirm-tv-alert"):
        runner.main()

    # PAPER K2 record-only admits target_account="ALPACA_PA1" even when daily drawdown is tripped.
    class _TrippedBroker(_TvConfirmBroker):
        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="98000",
                last_equity="100000",
            )

    tripped_brokers = {
        "ALPACA_PA1": _TrippedBroker(),
        "ALPACA_PA2": _TvConfirmBroker(),
        "ALPACA_PA3": _TvConfirmBroker(),
    }
    monkeypatch.setattr(
        execution,
        "PaperFarmCoordinator",
        lambda mdir: PaperFarmCoordinator(mdir, alpaca_clients=tripped_brokers),
    )
    tripped_preview = execution.submit_confirmed_tv_preset_paper(
        tmp_path,
        alert_id=str(sqqq["alert_id"]),
        qty=1,
        dry_run=True,
        now_utc=pre_now,
        target_account="ALPACA_PA1",
    )
    assert tripped_preview["ok"] is True and tripped_preview["dry_run"] is True
    assert tripped_preview["lane_account"] == "ALPACA_PA1"
    assert all(len(b.orders) == 0 for b in tripped_brokers.values())

    # Strict fail-closed refusal when the requested lane is account-gated/trading_blocked
    # (never silently fall back to another lane).
    class _BlockedBroker(_TvConfirmBroker):
        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=True,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

    blocked_brokers = {
        "ALPACA_PA1": _BlockedBroker(),
        "ALPACA_PA2": _TvConfirmBroker(),
        "ALPACA_PA3": _TvConfirmBroker(),
    }
    monkeypatch.setattr(
        execution,
        "PaperFarmCoordinator",
        lambda mdir: PaperFarmCoordinator(mdir, alpaca_clients=blocked_brokers),
    )
    with pytest.raises(PermissionError, match="ALPACA_PA1 unavailable or daily drawdown breaker"):
        execution.submit_confirmed_tv_preset_paper(
            tmp_path,
            alert_id=str(sqqq["alert_id"]),
            qty=1,
            dry_run=True,
            now_utc=pre_now,
            target_account="ALPACA_PA1",
        )
    assert all(len(b.orders) == 0 for b in brokers.values())
    assert all(len(b.orders) == 0 for b in tripped_brokers.values())
    assert all(len(b.orders) == 0 for b in blocked_brokers.values())


def test_reconcile_fills_accepts_etb_reentry_and_auto_reverse_and_fails_closed_unverified(
    tmp_path: Path,
) -> None:
    class _ShortReplayClient(_FakeTradingClient):
        def __init__(self, fills: list[dict[str, str]]) -> None:
            super().__init__()
            self._fills = fills

        def get(self, path: str, params: dict[str, str]) -> list[dict[str, str]]:
            assert path == "/account/activities/FILL"
            return [] if params.get("page_token") else self._fills

    ok_dir = tmp_path / "etb_ok"
    ok_dir.mkdir()
    ok_fills = [
        {
            "id": "exec-reentry-1",
            "order_id": "ord-1",
            "qty": "50",
            "cum_qty": "50",
            "side": "sell_short",
            "symbol": "EWZ",
            "transaction_time": "2026-11-27T12:12:15Z",
            "price": "34.23",
        },
        {
            "id": "exec-autorev-1",
            "order_id": "ord-2",
            "qty": "25",
            "cum_qty": "25",
            "side": "sell_short",
            "symbol": "SMCI",
            "transaction_time": "2026-11-27T12:13:05Z",
            "price": "42.10",
        },
    ]
    client = _ShortReplayClient(ok_fills)
    lane = AlpacaPaperLane("ALPACA_PA3", ok_dir, client, CrossLaneSymbolLock())
    s1 = lane.submit_guarded_entry(
        symbol="EWZ",
        side="SHORT",
        ref_price=Decimal("34.23"),
        arrival_price=Decimal("34.23"),
        origin="DIRECT_SHORT_ETB_REENTRY",
        prior_close=Decimal("34.00"),
        client_order_id="cid-etb-reentry",
        best_bid=Decimal("34.23"),
        best_ask=Decimal("34.23") + Decimal("0.02"),
        quote_time=datetime.now(UTC),
    )
    s2 = lane.submit_guarded_entry(
        symbol="SMCI",
        side="SHORT",
        ref_price=Decimal("42.10"),
        arrival_price=Decimal("42.10"),
        origin="DIRECT_SHORT_ETB_AUTO_REVERSE",
        prior_close=Decimal("42.00"),
        client_order_id="cid-etb-autorev",
        best_bid=Decimal("42.10"),
        best_ask=Decimal("42.10") + Decimal("0.02"),
        quote_time=datetime.now(UTC),
    )
    assert s1 is not None and s2 is not None
    client.confirmed["ord-1"] = SimpleNamespace(
        client_order_id="cid-etb-reentry", side=SimpleNamespace(value="sell")
    )
    client.confirmed["ord-2"] = SimpleNamespace(
        client_order_id="cid-etb-autorev", side=SimpleNamespace(value="sell")
    )
    assert reconcile_fills(lane) == 2
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as conn:
        rows = conn.execute(
            "SELECT symbol, borrow_tier, borrow_fee_usd FROM paper_tca_fills ORDER BY symbol"
        ).fetchall()
    assert rows == [("EWZ", "ETB", Decimal("0")), ("SMCI", "ETB", Decimal("0"))]

    # Unverified SHORT origins MUST still fail closed with ValueError.
    bad_dir = tmp_path / "etb_bad"
    bad_dir.mkdir()
    bad_client = _ShortReplayClient(
        [
            {
                "id": "exec-bad-1",
                "order_id": "ord-1",
                "qty": "10",
                "cum_qty": "10",
                "side": "sell_short",
                "symbol": "EWZ",
                "transaction_time": "2026-11-27T12:14:00Z",
                "price": "34.20",
            }
        ]
    )
    bad_lane = AlpacaPaperLane("ALPACA_PA3", bad_dir, bad_client, CrossLaneSymbolLock())
    s_bad = bad_lane.submit_guarded_entry(
        symbol="EWZ",
        side="SHORT",
        ref_price=Decimal("34.20"),
        arrival_price=Decimal("34.20"),
        origin="UNVERIFIED_SHORT",
        prior_close=Decimal("34.00"),
        client_order_id="cid-unverified-short",
        best_bid=Decimal("34.20"),
        best_ask=Decimal("34.20") + Decimal("0.02"),
        quote_time=datetime.now(UTC),
    )
    assert s_bad is not None
    bad_client.confirmed["ord-1"] = SimpleNamespace(
        client_order_id="cid-unverified-short", side=SimpleNamespace(value="sell")
    )
    with pytest.raises(ValueError, match="Short borrow evidence missing"):
        reconcile_fills(bad_lane)


def test_scanner_gap_fade_in_green_tape_uses_prev_daily_close_and_emits_reasons() -> None:
    """Green daily gap-up fading intraday downgrades CRASH(-1) -> NEUTRAL(0) with reasons."""
    from datetime import UTC, datetime, timedelta

    from tier0_sota.live.scanner import ExtremeMoverScanner

    now = datetime(2026, 11, 27, 14, 55, 0, tzinfo=UTC)  # 09:55 ET RTH

    def _bar(ts: datetime, o: float, h: float, low: float, c: float, v: float) -> SimpleNamespace:
        return SimpleNamespace(timestamp=ts, open=o, high=h, low=low, close=c, volume=v)

    def _fade_bars(start_px: float, end_px: float, vol: float = 500_000.0) -> list[SimpleNamespace]:
        out: list[SimpleNamespace] = []
        n = 35
        for i in range(n):
            frac = i / (n - 1)
            px = start_px + (end_px - start_px) * frac
            ts = now - timedelta(minutes=(n - i))
            out.append(_bar(ts, px * 1.0005, px * 1.001, px * 0.999, px, vol))
        return out

    bars_data = {
        # Gap-up open fading intraday (1m VWAP/MA30 negative), still green vs prev close.
        "SPY": _fade_bars(726.0, 721.5),
        "QQQ": _fade_bars(646.0, 639.5),
        "SOXX": _fade_bars(132.0, 129.8),
        "RSP": _fade_bars(218.0, 217.2),
        "SOXL": _fade_bars(35.10, 33.50, 2_000_000.0),
        "SOXS": _fade_bars(56.30, 59.30, 2_000_000.0),
        "XP": _fade_bars(17.30, 17.05, 4_000_000.0),
    }
    prev_closes = {
        "SPY": 716.70,  # +0.67% daily GREEN
        "QQQ": 633.93,  # +0.88% daily GREEN
        "SOXX": 127.98,  # +1.42% daily GREEN
        "RSP": 215.74,  # +0.68% daily GREEN
        "SOXL": 32.02,  # +4.62% daily GREEN
        "SOXS": 62.13,  # -4.55% daily RED
        "XP": 14.39,  # +18.49% daily GREEN
    }

    class _SnapDataClient:
        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return SimpleNamespace(data={s: bars_data[s] for s in syms if s in bars_data})

        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return {
                s: SimpleNamespace(
                    previous_daily_bar=SimpleNamespace(timestamp="2026-11-25", close=prev_closes[s])
                )
                for s in syms
                if s in prev_closes
            }

    sc = ExtremeMoverScanner(
        data_client=_SnapDataClient(),
        pin_symbols=("SOXL", "SOXS", "XP"),
        sec_allow_network=False,
    )
    doc = sc.scan(top_k=5, now_utc=now)
    mr = doc["macro_regime"]
    assert mr["raw_intraday_regime"] == -1
    assert mr["regime"] == 0
    assert mr["regime_label"] == "NEUTRAL"
    assert mr["regime_substate"] == "INTRADAY_GAP_FADE_IN_GREEN_TAPE"
    assert "INTRADAY_GAP_FADE_IN_GREEN_TAPE" in mr["regime_reason"]
    assert mr["spy_daily_pct"] > 0.5 and mr["soxx_daily_pct"] > 1.0
    assert mr["spy_intraday_pct"] < 0.0
    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert by_sym["XP"]["daily_change_pct"] == pytest.approx(18.49, abs=0.1)
    assert by_sym["XP"]["session_move_pct"] == pytest.approx(18.49, abs=0.1)
    assert by_sym["SOXL"]["daily_change_pct"] > 4.0
    assert by_sym["SOXS"]["daily_change_pct"] < -4.0
    assert "Macro:INTRADAY_GAP_FADE_IN_GREEN_TAPE" in by_sym["XP"]["ranking_reason"]
    assert by_sym["XP"]["market_feed_reason"] == mr["regime_reason"]


def test_rth_stop_replace_http_422_and_404_reconcile_without_entry_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 422/404 stop-fill races reconcile cleanly via fetch(); non-404/422 fails closed."""
    import time

    from alpaca.common.exceptions import APIError

    from tier0_sota.live.execution import Guard

    class _RaceBroker(_FakeTradingClient):
        def __init__(self, *, replace_status_code: int, child_terminal: str = "filled") -> None:
            super().__init__()
            self.identity = uuid4()
            self.replace_status_code = replace_status_code
            self.child_terminal = child_terminal
            self.replace_calls = 0
            self.fetch_calls = 0
            self.child_filled = False

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self) -> list[Any]:
            if self.child_filled:
                return []
            return [
                SimpleNamespace(
                    symbol="SOXL",
                    qty="-1",
                    avg_entry_price="32.30",
                    current_price="32.00",
                )
            ]

        def get_orders(self, request: Any = None) -> list[Any]:
            return []

        def _make_parent(self, child_st: str) -> SimpleNamespace:
            child = SimpleNamespace(
                id="child-soxl-stop",
                type="stop",
                qty="1",
                status=SimpleNamespace(value=child_st),
                replaced_by=None,
                symbol="SOXL",
                side=SimpleNamespace(value="buy"),
                stop_price="32.29",
                filled_qty="1" if child_st == "filled" else "0",
            )
            return SimpleNamespace(
                id="parent-soxl-short",
                client_order_id="noesis-tv-soxl-race",
                symbol="SOXL",
                status=SimpleNamespace(value="filled"),
                filled_qty="1",
                filled_avg_price="32.30",
                legs=[child],
                submitted_at=datetime.now(UTC),
                filled_at=datetime.now(UTC),
            )

        def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
            assert cid == "noesis-tv-soxl-race"
            return self._make_parent(self.child_terminal if self.child_filled else "new")

        def get_order_by_id(self, order_id: str, filter: Any = None) -> SimpleNamespace:
            self.fetch_calls += 1
            parent = self._make_parent(self.child_terminal if self.child_filled else "new")
            return parent.legs[0] if order_id == parent.legs[0].id else parent

        def replace_order_by_id(self, order_id: str, request: Any) -> SimpleNamespace:
            self.replace_calls += 1
            if self.replace_status_code in (404, 422):
                self.child_filled = True
            msg = (
                '{"code":42210000,"message":"order is not open"}'
                if self.replace_status_code == 422
                else "broker error"
            )
            raise APIError(
                msg,
                http_error=SimpleNamespace(
                    response=SimpleNamespace(status_code=self.replace_status_code)
                ),
            )

    # 1. Direct Guard.on_price(): HTTP 422 and HTTP 404 reconcile cleanly via fetch().
    for code in (422, 404):
        sub_dir = tmp_path / f"race_{code}"
        sub_dir.mkdir()
        broker = _RaceBroker(replace_status_code=code)
        lane = AlpacaPaperLane("ALPACA_PA3", sub_dir, broker, CrossLaneSymbolLock())
        parent = broker._make_parent("new")
        guard = Guard(
            lane=lane,
            client_id="noesis-tv-soxl-race",
            symbol="SOXL",
            side="SHORT",
            initial=Decimal("32.78"),
            stop=Decimal("32.35"),
            natr=Decimal("0.01"),
            entered_session="RTH",
            triggered=False,
            parent=parent,
            child=parent.legs[0],
        )
        guard.on_price(Decimal("32.00"), "RTH")
        assert broker.replace_calls == 1
        assert broker.fetch_calls >= 1
        assert guard.child.status.value == "filled"
        assert lane.counters.get("stop_replaces", 0) == 0
        # Subsequent tick sees reconciled terminal child and does not call replace again.
        guard.on_price(Decimal("31.90"), "RTH")
        assert broker.replace_calls == 1

    # 2. Non-404/422 broker errors (HTTP 500) must still fail closed.
    err_dir = tmp_path / "race_500"
    err_dir.mkdir()
    err_broker = _RaceBroker(replace_status_code=500)
    err_lane = AlpacaPaperLane("ALPACA_PA3", err_dir, err_broker, CrossLaneSymbolLock())
    err_parent = err_broker._make_parent("new")
    err_guard = Guard(
        lane=err_lane,
        client_id="noesis-tv-soxl-race",
        symbol="SOXL",
        side="SHORT",
        initial=Decimal("32.78"),
        stop=Decimal("32.35"),
        natr=Decimal("0.01"),
        entered_session="RTH",
        triggered=False,
        parent=err_parent,
        child=err_parent.legs[0],
    )
    with pytest.raises(APIError):
        err_guard.on_price(Decimal("32.00"), "RTH")

    # 3. Full run_execution() E2E: HTTP 422 stop-fill race keeps SUPERVISING (entry_fault=False).
    run_dir = tmp_path / "run_exec_422"
    run_dir.mkdir()
    pa3_broker = _RaceBroker(replace_status_code=422)
    brokers: dict[str, Any] = {
        "ALPACA_PA1": _FakeTradingClient(),
        "ALPACA_PA2": _FakeTradingClient(),
        "ALPACA_PA3": pa3_broker,
    }
    for acct in ("ALPACA_PA1", "ALPACA_PA2"):
        acct_id = uuid4()
        brokers[acct].get_account = lambda _id=acct_id: SimpleNamespace(
            id=_id,
            status=SimpleNamespace(value="ACTIVE"),
            account_blocked=False,
            trading_blocked=False,
            trade_suspended_by_user=False,
            equity="100000",
            last_equity="100000",
        )
        brokers[acct].get_all_positions = lambda: []
        brokers[acct].get_orders = lambda request=None: []

    farm = PaperFarmCoordinator(run_dir, alpaca_clients=brokers)
    with duckdb.connect(str(farm.lanes["ALPACA_PA3"].duckdb_path)) as db:
        execution._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
            "annual_rate,prior_close,initial_stop,natr_pct,active_stop,exit_triggered) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "noesis-tv-soxl-race",
                "SOXL",
                "SHORT",
                Decimal("32.30"),
                Decimal("32.30"),
                "RTH",
                "DIRECT_SHORT_ETB",
                Decimal("0"),
                Decimal("33.00"),
                Decimal("32.78"),
                Decimal("0.01"),
                Decimal("32.35"),
                False,
            ),
        )
    (run_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "macro_regime": {"regime": -1},
                "entries": [],
            }
        ),
        encoding="utf-8",
    )

    stop_evt = threading.Event()
    tick_done = threading.Event()
    hold_reported = threading.Event()
    write_json = execution._atomic_write_json

    def observe_report(path: Path, payload: dict[str, Any]) -> None:
        write_json(path, payload)
        if path.name == "paper_farm_execution_status.json" and payload["status"] == "ENTRY_HELD":
            hold_reported.set()

    monkeypatch.setattr(execution, "_atomic_write_json", observe_report)

    class _RaceStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.subscribed = threading.Event()

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.callback = callback
            if "SOXL" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if self.feed.value == "sip":
                assert hold_reported.wait(15)
                asyncio.run(
                    self.callback(
                        SimpleNamespace(symbol="SOXL", price=32.00, timestamp=datetime.now(UTC))
                    )
                )
                tick_done.set()
            assert stop_evt.wait(15)

        def stop(self) -> None:
            stop_evt.set()

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("PKTEST", "SECRET"))
    monkeypatch.setattr(execution, "StockDataStream", _RaceStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=SimpleNamespace()),
    )
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _mdir: farm)
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _mdir: True)
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")

    observed_live: dict[str, Any] | None = None
    worker = threading.Thread(
        target=execution.run_execution, args=(run_dir,), kwargs={"stop": stop_evt}
    )
    worker.start()
    try:
        assert tick_done.wait(15)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st_p = run_dir / "paper_farm_execution_status.json"
            if st_p.exists():
                snap = json.loads(st_p.read_text("utf-8"))
                if snap.get("status") == "SUPERVISING":
                    observed_live = snap
                    break
            time.sleep(0.1)
    finally:
        stop_evt.set()
        worker.join(timeout=15)

    assert pa3_broker.replace_calls == 1
    assert observed_live is not None
    assert observed_live["status"] == "SUPERVISING"
    assert observed_live["entry_fault"] is False
    assert observed_live["paper_only"] is True and observed_live["live_execution_enabled"] is False
    final_doc = json.loads((run_dir / "paper_farm_execution_status.json").read_text("utf-8"))
    assert final_doc["status"] == "STOPPED"
    assert final_doc["entry_fault"] is False


def test_scanner_full_market_sweep_captures_early_stage_and_smallcap_movers_without_warrants(
    tmp_path: Path,
) -> None:
    """Full-market sweep catches >=$1 movers (POM/UFG/XLAB/RETO/KYNB) & filters penny warrants."""
    from datetime import timedelta

    from tier0_sota.live.scanner import ExtremeMoverScanner

    now_utc = datetime(2026, 11, 27, 15, 17, tzinfo=UTC)  # 10:17 ET (RTH)
    t_bar = now_utc - timedelta(minutes=2)

    class _EmptyScreener:
        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(most_actives=[])

        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _FullMarketTrading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(symbol="POM", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="UFG", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="XLAB", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="RETO", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="KYNB", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="EWZS", tradable=True, exchange="NASDAQ"),
                SimpleNamespace(symbol="BRZU", tradable=True, exchange="ARCA"),
                SimpleNamespace(
                    symbol="GGROW", tradable=True, exchange="NASDAQ"
                ),  # 5-char W warrant
                SimpleNamespace(symbol="NMZ.RT", tradable=True, exchange="NYSE"),  # rights
                SimpleNamespace(symbol="SUBD", tradable=True, exchange="NASDAQ"),  # < $1 penny
            ]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym,
                shortable=True,
                easy_to_borrow=True,
                exchange="ARCA" if sym == "BRZU" else "NASDAQ",
            )

    def _snap(
        px: float, prev_c: float, dvol: float, pvol: float, dopen: float, dvwap: float
    ) -> SimpleNamespace:
        return SimpleNamespace(
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=px - 0.01, ask_price=px + 0.01
            ),
            latest_trade=SimpleNamespace(timestamp=now_utc, price=px),
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=dopen, close=px, volume=dvol, vwap=dvwap
            ),
            previous_daily_bar=SimpleNamespace(timestamp="2026-11-25", close=prev_c, volume=pvol),
        )

    snaps = {
        "POM": _snap(2.96, 1.61, 43_294_176, 5_253_127, 2.20, 2.75),
        "UFG": _snap(2.695, 1.72, 35_211_128, 34_343, 2.10, 2.55),
        "XLAB": _snap(2.10, 1.53, 3_625_428, 1_045_470, 1.85, 2.02),
        "RETO": _snap(4.91, 3.82, 7_245_206, 27_629, 4.30, 4.70),
        "KYNB": _snap(2.26, 1.86, 384_172, 1_264_637, 2.00, 2.18),
        "EWZS": _snap(12.10, 10.63, 2_930_000, 935_000, 11.40, 11.90),
        "BRZU": _snap(72.36, 59.93, 146_452, 44_720, 68.00, 71.00),
        "GGROW": _snap(2.00, 0.80, 5_000_000, 100_000, 1.00, 1.50),
        "SUBD": _snap(0.45, 0.20, 20_000_000, 1_000_000, 0.30, 0.40),
    }

    class _FullMarketData:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = getattr(req, "symbol_or_symbols", ())
            if isinstance(syms, str):
                syms = [syms]
            return {s: snaps[s] for s in syms if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = getattr(req, "symbol_or_symbols", ())
            data: dict[str, list[Any]] = {}
            for s in syms:
                px = snaps[s].latest_trade.price if s in snaps else 100.0
                data[s] = [
                    SimpleNamespace(
                        timestamp=t_bar - timedelta(minutes=1),
                        open=px * 0.99,
                        high=px * 1.01,
                        low=px * 0.98,
                        close=px * 0.995,
                        volume=200_000,
                    ),
                    SimpleNamespace(
                        timestamp=t_bar,
                        open=px * 0.995,
                        high=px * 1.01,
                        low=px * 0.99,
                        close=px,
                        volume=250_000,
                    ),
                ]
            return SimpleNamespace(data=data)

    scanner = ExtremeMoverScanner(
        screener_client=_EmptyScreener(),
        data_client=_FullMarketData(),
        trading_client=_FullMarketTrading(),
        pin_symbols=(),
        universe_cache_path=tmp_path / "nms_cache.json",
    )
    doc = scanner.scan(top_k=10, now_utc=now_utc)
    full_syms = {r["symbol"]: r for r in doc["full_market_top_movers"]}
    early_syms = {r["symbol"]: r for r in doc["early_stage_ignition_movers"]}
    inst_syms = {r["symbol"]: r for r in doc["entries"]}

    for expected in ("POM", "UFG", "XLAB", "RETO", "KYNB", "EWZS", "BRZU"):
        assert expected in full_syms, f"Missing {expected} from full_market_top_movers"
    assert "GGROW" not in full_syms and "NMZ.RT" not in full_syms and "SUBD" not in full_syms
    assert full_syms["POM"]["stage"] == "PARABOLIC_CLIMAX_SURGE"
    assert full_syms["XLAB"]["stage"] == "ACTIVE_EXTREME_EXPANSION"
    assert full_syms["KYNB"]["stage"] == "EARLY_STAGE_IGNITION"
    assert "KYNB" in early_syms and "EWZS" in early_syms and "BRZU" in early_syms
    assert "POM" not in early_syms  # already parabolic (+84%), not early stage
    assert "BRZU" in inst_syms and "EWZS" in inst_syms  # >= $10 injected into liquid lane
    assert "POM" not in inst_syms and "UFG" not in inst_syms  # < $10 never enters >=$10 auto lane
    assert doc["full_market_sweep_summary"]["universe_scanned"] == 8


def test_open_bounded_duckdb_retries_transient_locks_and_fails_fast_non_lock(
    tmp_path: Path, monkeypatch
) -> None:
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    db_path = tmp_path / "retry_lock.duckdb"
    real_connect = duckdb.connect
    transient_calls = 0

    def _flaky_connect(path: str | Path = ":memory:", *, read_only: bool = False, **kwargs: Any):
        nonlocal transient_calls
        if Path(path) == db_path:
            transient_calls += 1
            if transient_calls == 1:
                raise duckdb.IOException(
                    'IO Error: Could not set lock on file "retry_lock.duckdb": Conflicting lock'
                )
            if transient_calls == 2:
                raise duckdb.IOException(
                    'IO Error: Cannot open file "retry_lock.duckdb": Permission denied'
                )
        return real_connect(str(path), read_only=read_only, **kwargs)

    monkeypatch.setattr(duckdb, "connect", _flaky_connect)
    with open_bounded_duckdb(db_path, lock_attempts=4, lock_retry_base_sec=0.001) as conn:
        assert conn.execute("SELECT 42").fetchone() == (42,)
    assert transient_calls == 3

    # Non-lock IOException MUST fail immediately on attempt 1 without retrying.
    non_lock_calls = 0

    def _corrupt_connect(
        path: str | Path = ":memory:", *, read_only: bool = False, **kwargs: object
    ):
        nonlocal non_lock_calls
        non_lock_calls += 1
        raise duckdb.IOException("IO Error: File is not a valid DuckDB database file")

    monkeypatch.setattr(duckdb, "connect", _corrupt_connect)
    with pytest.raises(duckdb.IOException, match="not a valid DuckDB database"):
        open_bounded_duckdb(db_path, lock_attempts=6, lock_retry_base_sec=0.001)
    assert non_lock_calls == 1


def test_open_bounded_duckdb_env_defaults_and_kwarg_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.live.paper_farm import (
        _resolve_duckdb_lock_attempts,
        _resolve_duckdb_lock_retry_base_sec,
        open_bounded_duckdb,
    )

    db_path = tmp_path / "env_retry.duckdb"
    real_connect = duckdb.connect

    # 1. Env vars apply when defaults are omitted (with clamping & invalid fallbacks).
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_ATTEMPTS", "3")
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_RETRY_BASE_SEC", "0.0")
    assert _resolve_duckdb_lock_attempts(None) == 3
    assert _resolve_duckdb_lock_retry_base_sec(None) == 0.0

    calls = 0

    def _fail_twice(path: str | Path = ":memory:", *, read_only: bool = False, **kwargs: Any):
        nonlocal calls
        if Path(path) == db_path:
            calls += 1
            if calls <= 2:
                raise duckdb.IOException('IO Error: Could not set lock on file "env_retry.duckdb"')
        return real_connect(str(path), read_only=read_only, **kwargs)

    monkeypatch.setattr(duckdb, "connect", _fail_twice)
    with open_bounded_duckdb(db_path) as conn:
        assert conn.execute("SELECT 7").fetchone() == (7,)
    assert calls == 3

    # 2. Explicit kwargs override env vars so callers/tests remain deterministic.
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_ATTEMPTS", "10")
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_RETRY_BASE_SEC", "1.5")
    assert _resolve_duckdb_lock_attempts(2) == 2
    assert _resolve_duckdb_lock_retry_base_sec(0.0) == 0.0

    override_calls = 0

    def _always_locked(path: str | Path = ":memory:", *, read_only: bool = False, **kwargs: Any):
        nonlocal override_calls
        override_calls += 1
        raise duckdb.IOException('IO Error: Could not set lock on file "env_retry.duckdb"')

    monkeypatch.setattr(duckdb, "connect", _always_locked)
    with pytest.raises(duckdb.IOException, match="Could not set lock"):
        open_bounded_duckdb(db_path, lock_attempts=2, lock_retry_base_sec=0.0)
    assert override_calls == 2

    # 3. Clamping & invalid env fallbacks stay bounded.
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_ATTEMPTS", "999")
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_RETRY_BASE_SEC", "9.5")
    assert _resolve_duckdb_lock_attempts(None) == 120
    assert _resolve_duckdb_lock_retry_base_sec(None) == 2.0

    monkeypatch.setenv("TIER0_DUCKDB_LOCK_ATTEMPTS", "0")
    monkeypatch.setenv("TIER0_DUCKDB_LOCK_RETRY_BASE_SEC", "nan")
    assert _resolve_duckdb_lock_attempts(None) == 6
    assert _resolve_duckdb_lock_retry_base_sec(None) == 0.05


def test_ibkr_health_reuses_fresh_ready_ttl_and_backs_off_balance_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.live import runner

    adapter = IbkrPaperAdapter(tmp_path)
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "1")
    monkeypatch.setenv("TIER0_IBKR_HEALTH_TTL_SECS", "600")
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "300")

    probe_calls = 0
    probe_mode = "ready"

    def _fake_session_probe(**_kw: Any) -> dict[str, Any]:
        nonlocal probe_calls
        probe_calls += 1
        if probe_mode == "ready":
            return {
                "authenticated": True,
                "all_du_paper_accounts": True,
                "account_id": "DU" + "T999002",
                "equity": 250000.0,
                "tcp_reachable": True,
            }
        return {
            "authenticated": False,
            "all_du_paper_accounts": True,
            "account_id": None,
            "equity": None,
            "reason": "balance_timeout",
        }

    monkeypatch.setattr(runner, "_probe_ibkr_paper_session", _fake_session_probe)

    # 1. First live call runs probe once; second call within TTL reuses verified DU* status.
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 1
    doc1 = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc1["ready"] is True and doc1["account_id"] == "DU" + "T999002"
    assert isinstance(doc1["probe_checked_at_utc"], str)

    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 1
    doc2 = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc2["ready"] is True
    assert doc2["probe_checked_at_utc"] == doc1["probe_checked_at_utc"]
    assert doc2["heartbeat_utc"] >= doc1["heartbeat_utc"]

    # 2. Injected probe_fn ALWAYS bypasses cache immediately.
    injected_calls = 0

    def _injected(**_kw: Any) -> dict[str, Any]:
        nonlocal injected_calls
        injected_calls += 1
        return {
            "authenticated": True,
            "all_du_paper_accounts": True,
            "account_id": "DU" + "T999003",
            "equity": 300000.0,
            "tcp_reachable": True,
        }

    assert runner.ibkr_health(adapter, probe_fn=_injected) is True
    assert injected_calls == 1

    # 3. TCP down fails closed immediately despite fresh cache.
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "0")
    assert runner.ibkr_health(adapter) is False
    doc_down = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_down["ready"] is False and doc_down["probe_error"] == "tcp_unreachable"

    # 4. balance_timeout persists fail-closed ready=False and backs off without re-probing.
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "1")
    probe_mode = "timeout"
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 2
    doc_to1 = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_to1["ready"] is False and doc_to1["probe_error"] == "balance_timeout"

    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 2  # skipped during 300s backoff

    # 5. Once backoff expires, re-probes cleanly and recovers ready=True.
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "0")
    probe_mode = "ready"
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 3
    doc_rec = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc_rec["ready"] is True and doc_rec["probe_error"] is None


def test_ibkr_health_backs_off_node_exited_and_collects_probe_cycles_on_worker_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient `node_exited:` honors 300s backoff (fail-closed ready=False), non-transient/
    PermissionError never bypasses, and cyclic !Send probe objects drop on creating thread."""
    import gc
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tier0_sota.live import runner

    adapter = IbkrPaperAdapter(tmp_path)
    monkeypatch.setenv("IBKR_PAPER_TCP_REACHABLE", "1")
    monkeypatch.setenv("TIER0_IBKR_HEALTH_TTL_SECS", "600")
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "300")

    probe_calls = 0
    probe_mode = "node_exited_err"

    def _fake_probe(**_kw: Any) -> dict[str, Any]:
        nonlocal probe_calls
        probe_calls += 1
        if probe_mode == "node_exited_err":
            return {
                "authenticated": False,
                "all_du_paper_accounts": True,
                "account_id": None,
                "equity": None,
                "tcp_reachable": False,
                "reason": "node_exited:Failed to connect execution clients: INTERACTIVE_BROKERS",
            }
        if probe_mode == "node_exited_bare":
            return {
                "authenticated": False,
                "all_du_paper_accounts": True,
                "account_id": None,
                "equity": None,
                "tcp_reachable": False,
                "reason": "node_exited",
            }
        if probe_mode == "permission_error":
            raise PermissionError("Refused non-DU IBKR account; paper DU* account required")
        if probe_mode == "config_error":
            return {
                "authenticated": False,
                "all_du_paper_accounts": False,
                "equity": None,
                "reason": "du_account_unresolved",
            }
        return {
            "authenticated": True,
            "all_du_paper_accounts": True,
            "account_id": "DU" + "T999004",
            "equity": 175000.0,
            "tcp_reachable": True,
        }

    orig_probe = runner._probe_ibkr_paper_session
    monkeypatch.setattr(runner, "_probe_ibkr_paper_session", _fake_probe)

    # 1. `node_exited:...` persists ready=False and skips re-probe inside 300s backoff.
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 1
    doc1 = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc1["ready"] is False
    assert str(doc1["probe_error"]).startswith("node_exited:Failed to connect")

    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 1  # skipped during 300s backoff
    doc1_cached = json.loads(adapter.status_path.read_text(encoding="utf-8"))
    assert doc1_cached["ready"] is False
    assert doc1_cached["probe_checked_at_utc"] == doc1["probe_checked_at_utc"]

    # 2. Bare `node_exited` also honors backoff after TTL expiry; expires cleanly at 0s.
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "0")
    probe_mode = "node_exited_bare"
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 2
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "300")
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 2

    # 3. Non-transient errors (`du_account_unresolved`) & `PermissionError` NEVER back off.
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "0")
    probe_mode = "config_error"
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 3
    monkeypatch.setenv("TIER0_IBKR_ERROR_BACKOFF_SECS", "300")
    assert runner.ibkr_health(adapter) is True
    assert probe_calls == 4  # NOT skipped by backoff!

    probe_mode = "permission_error"
    with pytest.raises(PermissionError, match="non-DU"):
        runner.ibkr_health(adapter)
    assert probe_calls == 5
    with pytest.raises(PermissionError, match="non-DU"):
        runner.ibkr_health(adapter)
    assert probe_calls == 6  # PermissionError never suppressed by backoff

    # Even if a status file ever carried `node_exited:PermissionError:...`, fail closed.
    assert runner._is_transient_ibkr_probe_error("node_exited:PermissionError: refused") is False
    assert runner._is_transient_ibkr_probe_error("node_exited:Failed to connect") is True
    assert runner._is_transient_ibkr_probe_error("balance_timeout") is True
    assert runner._is_transient_ibkr_probe_error("du_account_unresolved") is False

    # 4. Same-thread cyclic collection inside `_probe_ibkr_paper_session` on worker thread.
    lifecycle: dict[str, int | None] = {"created_tid": None, "dropped_tid": None}

    class _UnsendableCycleSentinel:
        def __init__(self) -> None:
            self.created_tid = threading.get_ident()
            lifecycle["created_tid"] = self.created_tid
            self.self_ref: Any = self

        def __del__(self) -> None:
            lifecycle["dropped_tid"] = threading.get_ident()

    async def _fake_async_probe(**_kw: Any) -> dict[str, Any]:
        sentinel = _UnsendableCycleSentinel()
        assert sentinel.self_ref is sentinel
        return {
            "authenticated": False,
            "all_du_paper_accounts": True,
            "account_id": None,
            "equity": None,
            "tcp_reachable": False,
            "reason": "node_exited:Failed to connect execution clients: INTERACTIVE_BROKERS",
        }

    monkeypatch.setattr(runner, "_probe_ibkr_paper_session", orig_probe)
    monkeypatch.setattr(runner, "_probe_ibkr_paper_session_async", _fake_async_probe)
    main_tid = threading.get_ident()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ibkr-health") as pool:
        res = pool.submit(
            runner._probe_ibkr_paper_session,
            account_id="DU" + "T999004",
        ).result()
    gc.collect()
    assert res["reason"].startswith("node_exited:")
    assert lifecycle["created_tid"] is not None
    assert lifecycle["created_tid"] != main_tid
    assert lifecycle["dropped_tid"] == lifecycle["created_tid"]


def test_tca_order_level_notional_weighting_and_exit_context_trigger_timestamp(
    tmp_path: Path,
) -> None:
    """Order-level & notional-weighted TCA + native OTO exit trigger-time arrival benchmark."""
    from datetime import timedelta

    from tier0_sota.live.performance import aggregate_paper_farm_performance

    # 1. Partial-fill multiplicity (1 order x 5 partial fills at 20 bps, qty=10, px=20),
    #    1 large liquid order at 2 bps (qty=100, px=100), and 1 sub-$10 order (30 bps).
    pa3_db = tmp_path / "paper_lane_pa3.duckdb"
    with duckdb.connect(str(pa3_db)) as conn:
        conn.execute(
            "CREATE TABLE paper_tca_fills ("
            "account VARCHAR, broker_order_id VARCHAR, filled_qty DECIMAL(18, 6), "
            "fill_price DECIMAL(18, 6), execution_bps DECIMAL(18, 6), delay_bps DECIMAL(18, 6), "
            "implementation_shortfall_bps DECIMAL(18, 6), total_net_cost_bps DECIMAL(18, 6), "
            "borrow_fee_usd DECIMAL(18, 6), borrow_bps DECIMAL(18, 6), "
            "markout_60s_bps DECIMAL(18, 6))"
        )
        rows = [
            # 5 partial fills of order ord-split (total qty=10, notional=200, IS=20 bps)
            *(
                ("ALPACA_PA3", "ord-split", 2, 20.0, 4.0, 16.0, 20.0, 20.0, 0.0, 0.0, 5.0)
                for _ in range(5)
            ),
            # 1 liquid large order (qty=100, px=100, notional=10000, IS=2 bps)
            ("ALPACA_PA3", "ord-liq", 100, 100.0, 2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 10.0),
            # 1 sub-$10 order (qty=10, px=5, notional=50, IS=30 bps)
            ("ALPACA_PA3", "ord-sub", 10, 5.0, 30.0, 0.0, 30.0, 30.0, 0.0, 0.0, -5.0),
        ]
        conn.executemany(
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )

    prom_path = tmp_path / "metrics.prom"
    manifest = aggregate_paper_farm_performance(tmp_path, prom_output_path=prom_path)
    summary = manifest["summary"]
    # Raw row mean = (5*20 + 2 + 30) / 7 = 18.857143 (honest, never hidden!)
    assert summary["tca_fills_count"] == 7
    assert summary["unique_orders_count"] == 3
    assert summary["mean_is_bps"] == pytest.approx(132.0 / 7.0, rel=1e-5)
    # Order-level mean = (20 + 2 + 30) / 3 = 17.333333
    assert summary["order_mean_is_bps"] == pytest.approx(52.0 / 3.0, rel=1e-5)
    # Notional-weighted = (200*20 + 10000*2 + 50*30) / 10250 = 25500 / 10250 = 2.487805
    assert summary["notional_weighted_is_bps"] == pytest.approx(25500.0 / 10250.0, rel=1e-5)
    # Liquid >= $10: 6 rows, 2 orders -> order mean = 11.0, notional = (200*20 + 10000*2)/10200
    assert summary["liquid_ge10_fills_count"] == 6
    assert summary["liquid_ge10_orders_count"] == 2
    assert summary["liquid_ge10_order_mean_is_bps"] == pytest.approx(11.0, rel=1e-5)
    assert summary["liquid_ge10_notional_weighted_is_bps"] == pytest.approx(
        24000.0 / 10200.0, rel=1e-5
    )
    prom_text = prom_path.read_text(encoding="utf-8")
    for metric in (
        "tier0_paper_farm_combined_tca_mean_is_bps",
        "tier0_paper_farm_combined_tca_order_mean_is_bps",
        "tier0_paper_farm_combined_tca_notional_weighted_is_bps",
        "tier0_paper_farm_combined_tca_liquid_ge10_order_mean_is_bps",
        "tier0_paper_farm_combined_tca_liquid_ge10_notional_weighted_is_bps",
    ):
        assert metric in prom_text

    # 2. Native OTO STOP_MARKET exit_context benchmarks arrival mid at filled_at (trigger time),
    #    not at 20-minute-old parent entry submitted_at.
    entry_ts = datetime(2026, 11, 25, 15, 0, tzinfo=UTC)
    fill_ts = entry_ts + timedelta(minutes=20)
    parent = SimpleNamespace(
        id="par-1",
        side=SimpleNamespace(value="buy"),
        legs=[SimpleNamespace(id="stop-leg-1")],
    )
    child = SimpleNamespace(
        id="stop-leg-1",
        replaces=None,
        symbol="EWZS",
        side=SimpleNamespace(value="sell"),
        stop_price="11.99",
        client_order_id="oto-stop-1",
        submitted_at=entry_ts,
        filled_at=fill_ts,
    )

    class _OtoBroker:
        def get_order_by_client_id(self, _cid: str) -> SimpleNamespace:
            return parent

        def get_order_by_id(self, _oid: str, *_a: Any) -> SimpleNamespace:
            return parent

    seen_end_ts: list[datetime] = []

    class _Quotes:
        def get_stock_quotes(self, req: Any) -> SimpleNamespace:
            end_utc = req.end if req.end.tzinfo is not None else req.end.replace(tzinfo=UTC)
            seen_end_ts.append(end_utc)
            bid_px, ask_px = (11.98, 12.00) if end_utc == fill_ts else (12.15, 12.17)
            return SimpleNamespace(
                data={
                    "EWZS": [
                        SimpleNamespace(
                            bid_price=bid_px,
                            ask_price=ask_px,
                            timestamp=end_utc - timedelta(seconds=1),
                        )
                    ]
                }
            )

    lane = AlpacaPaperLane("ALPACA_PA3", tmp_path / "oto", _OtoBroker(), CrossLaneSymbolLock())
    ctx = exit_context(lane, child, {"signal-1": ("EWZS",)}, _Quotes())
    assert seen_end_ts == [fill_ts]
    assert ctx is not None
    assert ctx[2] == Decimal("11.99")
    assert ctx[3] == Decimal("11.99")
    assert ctx[8] == fill_ts


def test_run_cycle_runs_ibkr_health_concurrently_without_stalling_scanner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    """run_cycle decouples slow IBKR :4002 probe from scanner.scan() (fail-closed preserved)."""
    from datetime import timedelta

    from tests.alpaca_sim import FaultInjectingAlpacaSim
    from tests.tv_pack_fixtures import available_scan

    from tier0_sota.live import performance, runner
    from tier0_sota.tv import tickets

    ibkr_started = threading.Event()
    scanner_ran_during_ibkr = threading.Event()
    release_ibkr = threading.Event()

    def _slow_ibkr_health(_adapter: Any) -> bool:
        ibkr_started.set()
        release_ibkr.wait(timeout=5.0)
        return True

    class _FakeScanner:
        data_client = None

        def scan(self, *, top_k: int, output_path: Path) -> dict[str, Any]:
            assert ibkr_started.wait(timeout=5.0)
            scanner_ran_during_ibkr.set()
            release_ibkr.set()
            doc = {
                "schema_version": "tier0.whole-market-movers.v2",
                "status": "AVAILABLE",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "ranked_count": 1,
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [{"symbol": "XYZ", "last_price": 20, "rank": 1}],
            }
            doc = available_scan(doc)
            output_path.write_text(json.dumps(doc), encoding="utf-8")
            return doc

    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(runner, "ibkr_health", _slow_ibkr_health)
    monkeypatch.setattr(
        runner,
        "PaperFarmCoordinator",
        lambda mdir: SimpleNamespace(
            lanes={},
            ibkr=SimpleNamespace(
                status_path=mdir / "ibkr_du_4002_live_automation_status.json",
                rate_budget_max_rpm=3000,
                rate_budget=SimpleNamespace(exit_reserve_rpm=300),
            ),
        ),
    )
    monkeypatch.setattr(
        runner.ExtremeMoverScanner,
        "from_env",
        classmethod(lambda _cls, **_kw: _FakeScanner()),
    )
    monkeypatch.setattr(runner, "refresh_accounts", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        runner,
        "build_live_lane_preset_bundle",
        lambda *_a, **_kw: {"top_potential_symbols": []},
    )
    monkeypatch.setattr(
        runner,
        "reconcile_staged_tv_presets_for_engine",
        lambda *_a, **_kw: {
            "schema_version": "tier0.tv-engine-coordination.v1",
            "staged_alerts_evaluated": 0,
            "ready_for_operator_confirm_count": 0,
            "blocked_count": 0,
            "active_positions_count": 0,
            "adopted_external_positions_count": 0,
            "synthetic_offhours_trailed_count": 0,
            "peak_reverse_armed_count": 0,
            "rapid_reentry_ready_count": 0,
            "any_breaker_tripped": False,
            "venue_order_handles": {"combined_max_rpm": 6000},
        },
    )
    monkeypatch.setattr(
        runner,
        "refresh_tickets_from_paths",
        lambda **_kw: {"staged_count": 0, "standby_presets": []},
    )
    monkeypatch.setattr(
        runner,
        "aggregate_paper_farm_performance",
        lambda *_a, prom_output_path=None, **_kw: (
            prom_output_path.write_text("# ok\n", encoding="utf-8") if prom_output_path else None,
            {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "summary": {"tca_fills_count": 0},
                "tv_half_auto": {},
                "per_lane": {},
                "paper_live_deployed": False,
            },
        )[1],
    )
    from tier0_sota.live import execution

    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _d: True)

    res = runner.run_cycle(tmp_path, top_k=5, pins=("SPY",))
    assert scanner_ran_during_ibkr.is_set()
    assert res["ibkr_tcp_reachable"] is True
    assert res["paper_only"] is True
    assert res["live_execution_enabled"] is False

    from tier0_sota.openbb_backend import main as dashboard

    monkeypatch.setattr(dashboard, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "LIVE_MANIFEST_DIR", tmp_path / "none")
    status = tmp_path / "paper_farm_live_auto_entry_status.json"
    current = dashboard.rpm_and_multifeed_conviction()[0]
    assert current["observer_status"] == "OK" and current["scan_rows"] == 1
    healthy = json.loads(status.read_text())
    unavailable = dict(healthy, status="UNAVAILABLE")
    status.write_text(json.dumps(unavailable))
    with (
        subtests.test("unavailable lane"),
        pytest.raises(dashboard._InvalidEvidence, match="OBSERVER_UNAVAILABLE"),
    ):
        dashboard._check_paper_lane("ALPACA_PA1", datetime.now(UTC), {}, unavailable, {}, {}, "RTH")
    with subtests.test("unavailable view"):
        row = dashboard.rpm_and_multifeed_conviction()[0]
        assert row["observer_status"] == "UNAVAILABLE"
        assert row["scan_rows"] is None and row["conviction_regime"] == "UNKNOWN"
    for age, expected in [(170, "OK"), (-6, "UNKNOWN")]:
        with subtests.test(age=age):
            status.write_text(
                json.dumps(
                    dict(
                        healthy,
                        generated_at_utc=(datetime.now(UTC) - timedelta(seconds=age)).isoformat(),
                    )
                )
            )
            assert dashboard.rpm_and_multifeed_conviction()[0]["observer_status"] == expected
    status.write_text(
        json.dumps(
            dict(
                healthy,
                generated_at_utc=(datetime.now(UTC) - timedelta(seconds=181)).isoformat(),
                scan_rows=731,
            )
        )
    )
    old = dashboard.rpm_and_multifeed_conviction()[0]
    assert old["observer_status"] == "STALE" and old["observer_age_secs"] > 180
    assert old["scan_rows"] is None and old["conviction_regime"] == "UNKNOWN"

    def fail_refresh(**_kwargs: Any) -> None:
        raise ValueError("hash verification failed")

    monkeypatch.setattr(runner, "refresh_tickets_from_paths", fail_refresh)
    result = runner.run_cycle(tmp_path, top_k=5, pins=("SPY",))
    assert result["ticket_refresh"]["error"] == "ValueError"
    assert json.loads(status.read_text())["ticket_refresh"] == result["ticket_refresh"]
    monkeypatch.setattr(runner, "refresh_tickets_from_paths", tickets.refresh_tickets_from_paths)
    monkeypatch.setenv("TIER0_OTLP_METRICS_URL", "")
    monkeypatch.setattr(
        runner, "aggregate_paper_farm_performance", performance.aggregate_paper_farm_performance
    )
    for fault_case in (
        "SystemExit",
        "reader exit",
        "PermissionError",
        "ENOSPC",
        "PACK_LOCKED",
        "PINE_PACK_MISMATCH",
    ):
        with subtests.test(fault_case=fault_case), monkeypatch.context() as local:
            import errno
            import fcntl
            from unittest.mock import Mock

            root = tmp_path / fault_case
            pack = root / "tv_sota_pack"
            pack.mkdir(parents=True)
            local.setattr(dashboard, "TV_PACK_DIR", pack)
            local.setattr(dashboard, "MANIFEST_DIR", root)
            runner.run_cycle(root, top_k=5, pins=())
            assert (pack / "live_half_auto_tickets.json").is_file()
            with (pack / ".tv_pack.lock").open("a") as lock:
                if fault_case == "SystemExit":
                    local.setattr(
                        runner, "refresh_tickets_from_paths", Mock(side_effect=SystemExit(2))
                    )
                elif fault_case == "reader exit":
                    local.setattr(tickets, "read_ticket_pack", Mock(side_effect=SystemExit(2)))
                elif fault_case == "PermissionError":
                    pack.chmod(0)
                elif fault_case == "ENOSPC":
                    local.setattr(
                        runner,
                        "reconcile_staged_tv_presets_for_engine",
                        Mock(side_effect=OSError(errno.ENOSPC, "full")),
                    )
                elif fault_case == "PACK_LOCKED":
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    (pack / "old.pine").write_text("old")
                try:
                    before = datetime.now(UTC)
                    runner.run_cycle(root, top_k=5, pins=())
                except SystemExit:
                    pytest.fail("ticket SystemExit escaped")
                finally:
                    pack.chmod(0o700)
            fresh = json.loads((root / status.name).read_bytes())
            assert datetime.fromisoformat(fresh["generated_at_utc"]) >= before
            expected_error = "SystemExit" if fault_case == "reader exit" else fault_case
            assert fresh["ticket_refresh"]["error"] == expected_error
            assert fresh["scan_rows"] == 1 and fresh["tickets"] is None
            perf = json.loads((root / "paper_farm_live_performance_manifest.json").read_bytes())
            tv = perf["tv_half_auto"]
            assert tv["reason"] == expected_error
            if fault_case == "reader exit":
                workflow = json.loads(
                    (root / "1000rpm_lossless_workflow_manifest.json").read_bytes()
                )
                tier = workflow["tiers"]["tier2_tv_half_auto"]
                assert tier["reason"] == expected_error and tier["tickets_count"] is None
            for key in (
                "tickets_count",
                "unusual_vol_count",
                "darkpool_hits_count",
                "pine_shas",
                "tv_openbb_rows",
                "top_symbols",
            ):
                assert tv[key] is None
            assert "tier0_tv_half_auto_" not in (root / "paper_farm_metrics.prom").read_text()
            if fault_case == "PINE_PACK_MISMATCH":
                metrics = performance.record_paper_farm_telemetry(perf)
                assert not {name for _, _, name, _ in performance._TV_PACK_GAUGES}.intersection(
                    metrics["otel_metric_names"]
                )
                for view in (dashboard.tv_staged_presets, dashboard.tv_ecosystem_convergence):
                    assert view()[0]["reason"] == fault_case
    with monkeypatch.context() as local, pytest.raises(KeyboardInterrupt):
        local.setattr(runner, "refresh_tickets_from_paths", Mock(side_effect=KeyboardInterrupt()))
        runner.run_cycle(tmp_path / "interrupt", top_k=5, pins=())

    calls = []
    canonical = tickets.CANONICAL_PINE_SCRIPTS[0]
    for kind in ("canonical", "mixed", "retired"):
        root = tmp_path / kind
        pack = root / "tv_sota_pack"
        pack.mkdir(parents=True)
        if kind != "retired":
            assert tickets.sync_pine_scripts_to_pack(pack)
        extra = pack / "tier0_omni_sota_24x5.pine"
        if kind != "canonical":
            extra.write_text("retired")
        receipt = pack / "tv_mcp_sync_receipt.json"
        receipt.write_text(json.dumps({"paper_only": True}))
        before = {
            f.name: (f.stat().st_ino, f.stat().st_mtime_ns, f.read_bytes())
            for f in pack.glob("*.pine")
        }
        target = root / status.name
        target.write_bytes(status.read_bytes())
        res = runner.run_cycle(root, top_k=5, pins=())
        fresh = json.loads(target.read_text())
        assert fresh["scan_rows"] == 1 and fresh["prom_metrics_written"]
        assert fresh["ticket_refresh"] == res["ticket_refresh"]
        assert fresh["ticket_refresh"]["ok"] is (kind == "canonical")
        assert (pack / "live_half_auto_tickets.json").exists() is (kind == "canonical")
        if kind != "canonical":
            assert {f.name for f in pack.iterdir()} == set(before) | {receipt.name, ".tv_pack.lock"}
            assert before == {
                f.name: (f.stat().st_ino, f.stat().st_mtime_ns, f.read_bytes())
                for f in pack.glob("*.pine")
            }
            assert fresh["ticket_refresh"]["unexpected_pine_files"] == [extra.name]
            fault = json.loads(receipt.read_text())
            assert fault["unexpected_pine_files"] == [extra.name]
            assert fault["pine_destination_parity_ok"] is False
            assert fault["missing_pine_files"] == ([canonical] if kind == "retired" else [])
            assert fresh["tickets"] is None and not fresh["tv_half_auto"]
        monkeypatch.setattr(dashboard, "MANIFEST_DIR", root)
        row = dashboard.rpm_and_multifeed_conviction()[0]
        assert row["scan_rows"] == 1 and row["conviction_regime"] == "NEUTRAL"
        # Exercise the paper lane and simulated native protective exit with each pack in place.
        sim = FaultInjectingAlpacaSim()
        sim.set_price("NVDA", "100.00")
        lane = AlpacaPaperLane("ALPACA_PA1", root, sim, CrossLaneSymbolLock())
        entry = lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100"),
            session="RTH",
            client_order_id="sim-ticket-independence",
        )
        assert entry and entry["protective_stop_mode"] == "NATIVE_OTO_STOP"
        (stop,) = sim.inspect_orders("open", "NVDA")
        assert Decimal(str(stop.stop_price)) == Decimal(str(entry["stop_price"]))
        sim.set_price("NVDA", str(Decimal(str(stop.stop_price)) - Decimal("0.01")))
        assert sim.inspect_order(stop.id).status.value == "filled"
        assert sim.inspect_position("NVDA") is None
        calls.append([c.payload for c in sim.calls("submit_order")])
    assert calls[0] == calls[1] == calls[2]

    # PermissionError from ibkr_health MUST still propagate fail-closed!
    def _live_refusal(_adapter: Any) -> bool:
        raise PermissionError("Refused non-DU IBKR account")

    monkeypatch.setattr(runner, "ibkr_health", _live_refusal)
    ibkr_started.set()
    with pytest.raises(PermissionError, match="non-DU"):
        runner.run_cycle(tmp_path, top_k=5, pins=("SPY",))


def test_prewall_ushape_tod_rvol_curve_early_close_and_flat_vs_shock_open(
    tmp_path: Path,
) -> None:
    """Pre-wall U-shape ToD RVOL: monotonicity, checkpoints, early-close ec_scale, FPR vs shock."""
    from datetime import date, timedelta
    from zoneinfo import ZoneInfo

    from tier0_sota.live.scanner import (
        TOD_RVOL_EARLY_CLOSE_SCALE,
        TOD_RVOL_PM_SHARE_OF_FULLDAY,
        TOD_RVOL_RTH_CDF_B,
        TOD_RVOL_RTH_CDF_ONE_MINUS_B,
        TOD_RVOL_RTH_CDF_P,
        TOD_RVOL_RTH_SHARE_OF_FULLDAY,
        ExtremeMoverScanner,
        _compute_same_session_rvol,
        _estimate_session_elapsed_fraction,
        _xnys_rth_close_hm,
        compute_rth_tod_cdf,
        compute_tod_expected_volume_fraction,
        compute_tod_rvol,
    )

    ny = ZoneInfo("America/New_York")

    # 1. Strict monotonicity & bounds: 0 < F_RTH(u) <= 1.0 on regular (390m) & early-close (210m).
    for sess_mins in (390.0, 210.0):
        grid = [1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, sess_mins]
        vals = [compute_rth_tod_cdf(m, rth_session_mins=sess_mins) for m in grid]
        assert all(0.0 < v <= 1.0 for v in vals)
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
        assert vals[-1] == pytest.approx(1.0, abs=1e-9)
        assert compute_rth_tod_cdf(0.0, rth_session_mins=sess_mins) == pytest.approx(vals[0])
        assert compute_rth_tod_cdf(sess_mins + 50.0, rth_session_mins=sess_mins) == pytest.approx(
            1.0
        )

    # 2. Regular RTH checkpoints (09:35, 09:45, 10:00, 10:30 ET on regular session 2026-10-15 EDT).
    assert _xnys_rth_close_hm(date(2026, 10, 15)) == 960
    reg_checkpoints = [(9, 35, 5.0), (9, 45, 15.0), (10, 0, 30.0), (10, 30, 60.0)]
    prev_frac = 0.0
    for hh, mm, elapsed_m in reg_checkpoints:
        ts_utc = datetime(2026, 10, 15, hh, mm, tzinfo=ny).astimezone(UTC)
        u = elapsed_m / 390.0
        expected_cdf = TOD_RVOL_RTH_CDF_ONE_MINUS_B * (
            u**TOD_RVOL_RTH_CDF_P
        ) + TOD_RVOL_RTH_CDF_B * (u**6)
        expected_fullday = (
            TOD_RVOL_PM_SHARE_OF_FULLDAY + TOD_RVOL_RTH_SHARE_OF_FULLDAY * expected_cdf
        )
        got_fullday = compute_tod_expected_volume_fraction(ts_utc, "RTH")
        assert got_fullday == pytest.approx(expected_fullday, rel=1e-6)
        assert _estimate_session_elapsed_fraction(ts_utc, "RTH") == pytest.approx(got_fullday)
        assert compute_tod_expected_volume_fraction(
            ts_utc, "RTH", include_premarket=False
        ) == pytest.approx(TOD_RVOL_RTH_SHARE_OF_FULLDAY * expected_cdf, rel=1e-6)
        # Strictly above legacy naive linear clock max(0.05, m / 390) across opening hour.
        assert got_fullday > max(0.05, elapsed_m / 390.0)
        assert got_fullday > prev_frac
        prev_frac = got_fullday

    # 3. XNYS 13:00 ET early-close sessions (pre-wall 2025-11-28 & Black Friday 2026-11-27).
    for ec_day in (date(2025, 11, 28), date(2026, 11, 27)):
        assert _xnys_rth_close_hm(ec_day) == 780
        ts_ec_945 = datetime(ec_day.year, ec_day.month, ec_day.day, 9, 45, tzinfo=ny).astimezone(
            UTC
        )
        expected_ec_945 = TOD_RVOL_EARLY_CLOSE_SCALE * (
            TOD_RVOL_PM_SHARE_OF_FULLDAY
            + TOD_RVOL_RTH_SHARE_OF_FULLDAY * compute_rth_tod_cdf(15.0, rth_session_mins=210.0)
        )
        assert compute_tod_expected_volume_fraction(ts_ec_945, "RTH") == pytest.approx(
            expected_ec_945, rel=1e-6
        )
        ts_ec_ah = datetime(ec_day.year, ec_day.month, ec_day.day, 13, 30, tzinfo=ny).astimezone(
            UTC
        )
        assert compute_tod_expected_volume_fraction(ts_ec_ah, "AFTER_HOURS") == pytest.approx(
            TOD_RVOL_EARLY_CLOSE_SCALE + 0.06 * (30.0 / 240.0)
        )

    # 4. Flat-open FPR protection vs shock-open detection (direct formula + 09:30 auction guard).
    reg_945_utc = datetime(2026, 10, 15, 9, 45, tzinfo=ny).astimezone(UTC)
    flat_daily_vol = 1_067_000.0  # empirical median 15m cumulative volume (~10.67% of 10M full day)
    shock_daily_vol = 2_800_000.0  # true shock open (~28% of 10M full day in first 15m)
    flat_rvol = compute_tod_rvol(flat_daily_vol, 10_000_000.0, reg_945_utc, "RTH")
    shock_rvol = compute_tod_rvol(shock_daily_vol, 10_000_000.0, reg_945_utc, "RTH")
    assert flat_rvol < 1.5  # legacy linear clock falsely gave 0.1067 / 0.05 = 2.13x >= 1.5
    assert shock_rvol >= 2.0  # shock open cleanly clears min_rvol >= 1.5 & ignition >= 2.0

    # Early-close Black Friday shock: 16% of regular-day vol in 15m would fail without ec_scale.
    bf_945_utc = datetime(2026, 11, 27, 9, 45, tzinfo=ny).astimezone(UTC)
    bf_shock_rvol = compute_tod_rvol(1_600_000.0, 10_000_000.0, bf_945_utc, "RTH")
    assert bf_shock_rvol >= 2.0

    # _compute_same_session_rvol excludes the 09:30 ET opening-auction bar from RTH prior baseline.
    open_930_utc = datetime(2026, 10, 15, 9, 30, tzinfo=ny).astimezone(UTC)
    rth_15_bars = [
        _make_ts_bar(
            open_930_utc + timedelta(minutes=i),
            100.0,
            100.2,
            500_000.0 if i == 0 else (160_000.0 if i >= 10 else 100_000.0),
        )
        for i in range(15)
    ]
    assert _compute_same_session_rvol(rth_15_bars, "RTH") == pytest.approx(1.6, rel=1e-6)

    # 5. End-to-end ExtremeMoverScanner.scan() at 09:45 ET on regular day & Black Friday close.
    def _run_open15_scan(
        scan_utc: datetime, snaps: dict[str, Any], bars: dict[str, list[Any]]
    ) -> dict[str, Any]:
        class _EmptyScreener:
            def get_most_actives(self, _req: Any) -> SimpleNamespace:
                return SimpleNamespace(most_actives=[])

            def get_market_movers(self, _req: Any) -> SimpleNamespace:
                return SimpleNamespace(gainers=[], losers=[])

        class _Trading:
            def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
                return [SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ") for s in snaps]

            def get_asset(self, sym: str) -> SimpleNamespace:
                return SimpleNamespace(
                    symbol=sym, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
                )

        class _Data:
            def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
                syms = getattr(req, "symbol_or_symbols", ())
                syms = [syms] if isinstance(syms, str) else list(syms)
                return {s: snaps[s] for s in syms if s in snaps}

            def get_stock_bars(self, req: Any) -> SimpleNamespace:
                syms = getattr(req, "symbol_or_symbols", ())
                return SimpleNamespace(data={s: bars[s] for s in syms if s in bars})

        sc = ExtremeMoverScanner(
            screener_client=_EmptyScreener(),
            data_client=_Data(),
            trading_client=_Trading(),
            pin_symbols=tuple(snaps),
            universe_cache_path=tmp_path / f"nms_{scan_utc.date().isoformat()}.json",
        )
        return sc.scan(top_k=10, now_utc=scan_utc)

    def _mk_snap(
        at: datetime, px: float, prev_c: float, dvol: float, pvol: float
    ) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(price=px, size=100, timestamp=at),
            latest_quote=SimpleNamespace(
                bid_price=px - 0.01, ask_price=px + 0.01, bid_size=100, ask_size=100, timestamp=at
            ),
            daily_bar=SimpleNamespace(
                timestamp=at, open=prev_c, close=px, volume=dvol, vwap=(prev_c + px) / 2.0
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp="2026-11-25" if at.month == 11 else "2026-10-14",
                close=prev_c,
                volume=pvol,
            ),
        )

    # Regular 09:45 ET: FLAT has normal 10.67% volume (with noisy last-5m bar uptick) -> blocked;
    # SOXS has 28% crash volume (even with tapering post-open bars) -> extreme_mover_eligible True.
    reg_bars = {
        "FLAT": [
            _make_ts_bar(
                open_930_utc + timedelta(minutes=i),
                50.0,
                51.8,  # +3.6% move, but flat full-day volume pace
                40_000.0 if i < 10 else 120_000.0,
            )
            for i in range(15)
        ],
        "SOXS": [
            _make_ts_bar(
                open_930_utc + timedelta(minutes=i),
                30.0,
                31.8,  # +6.0% surge on heavy opening shock volume that tapers slightly after 09:30
                600_000.0 if i == 0 else (200_000.0 if i < 10 else 110_000.0),
            )
            for i in range(15)
        ],
    }
    reg_snaps = {
        "FLAT": _mk_snap(reg_945_utc, 51.8, 50.0, flat_daily_vol, 10_000_000.0),
        "SOXS": _mk_snap(reg_945_utc, 31.8, 30.0, shock_daily_vol, 10_000_000.0),
    }
    reg_doc = _run_open15_scan(reg_945_utc, reg_snaps, reg_bars)
    reg_by_sym = {e["symbol"]: e for e in reg_doc["entries"]}
    assert reg_doc["full_market_sweep_summary"]["tod_rvol_early_close"] is False
    assert reg_by_sym["FLAT"]["rvol_normalized"] < 1.5
    assert reg_by_sym["FLAT"]["extreme_mover_eligible"] is False
    assert reg_by_sym["SOXS"]["rvol_normalized"] >= 2.0
    assert reg_by_sym["SOXS"]["extreme_mover_eligible"] is True

    # Black Friday early-close 09:45 ET: SOXS 16% of regular-day volume passes via ec_scale=0.4026.
    bf_open_930 = datetime(2026, 11, 27, 9, 30, tzinfo=ny).astimezone(UTC)
    bf_bars = {
        "SOXS": [
            _make_ts_bar(
                bf_open_930 + timedelta(minutes=i),
                30.0,
                31.6,
                400_000.0 if i == 0 else (120_000.0 if i < 10 else 75_000.0),
            )
            for i in range(15)
        ]
    }
    bf_snaps = {"SOXS": _mk_snap(bf_945_utc, 31.6, 30.0, 1_600_000.0, 10_000_000.0)}
    bf_doc = _run_open15_scan(bf_945_utc, bf_snaps, bf_bars)
    bf_by_sym = {e["symbol"]: e for e in bf_doc["entries"]}
    assert bf_doc["full_market_sweep_summary"]["tod_rvol_early_close"] is True
    assert bf_by_sym["SOXS"]["rvol_normalized"] >= 2.0
    assert bf_by_sym["SOXS"]["extreme_mover_eligible"] is True


@pytest.mark.usefixtures("last_closes_in_time")
def test_scanner_reverse_split_spread_gate_adv20_pm_tod_rvol_vwap_cap_and_vixy_proxy(
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    """Verify reverse-split adj, spread gate, ADV_20, PM ToD RVOL, VWAP cap & VIXY proxy."""
    from datetime import date, timedelta
    from zoneinfo import ZoneInfo

    from tier0_sota.live.scanner import (
        TOD_RVOL_PM_SHARE_OF_FULLDAY,
        ExtremeMoverScanner,
        compute_tod_expected_volume_fraction,
    )

    ny = ZoneInfo("America/New_York")
    # 1. PRE_MARKET ToD RVOL scaling uses TOD_RVOL_PM_SHARE_OF_FULLDAY (0.01871) with 0.002 floor.
    pm_700 = datetime(2026, 11, 27, 7, 0, tzinfo=ny).astimezone(UTC)
    assert compute_tod_expected_volume_fraction(pm_700, "PRE_MARKET") == pytest.approx(
        TOD_RVOL_PM_SHARE_OF_FULLDAY * (180.0 / 330.0), rel=1e-6
    )
    pm_405 = datetime(2026, 11, 27, 4, 5, tzinfo=ny).astimezone(UTC)
    assert compute_tod_expected_volume_fraction(pm_405, "PRE_MARKET") == pytest.approx(0.002)

    # 2. End-to-end RTH sweep: INLF (1-for-16 reverse split), FIEE (1163 bps dead spread),
    #    GDEV (+17.1% extended over VWAP), CLN1 (clean early-stage mover w/ ADV_20), VIXY proxy.
    now_rth = datetime(2026, 11, 27, 10, 30, tzinfo=ny).astimezone(UTC)
    prior_day = datetime(2026, 11, 25, 16, 0, tzinfo=ny).astimezone(UTC)

    def _snap(
        px: float,
        prev_c: float,
        dvol: float,
        pvol: float,
        *,
        dvwap: float,
        bid: float,
        ask: float,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_rth, price=px),
            latest_quote=SimpleNamespace(timestamp=now_rth, bid_price=bid, ask_price=ask),
            daily_bar=SimpleNamespace(
                timestamp=now_rth, open=dvwap, close=px, volume=dvol, vwap=dvwap
            ),
            previous_daily_bar=SimpleNamespace(close=prev_c, volume=pvol, timestamp=prior_day),
        )

    snaps = {
        "INLF": _snap(
            2.42, 0.1626, 400_000.0, 6_400_000.0, dvwap=2.45, bid=2.41, ask=2.43
        ),  # 1-for-16 reverse split -> adj prev=2.6016 (-6.98%, NOT +1388%!)
        "FIEE": _snap(
            1.80, 1.40, 600_000.0, 200_000.0, dvwap=1.78, bid=1.70, ask=1.91
        ),  # spread 1163.4 bps > 500 bps -> excluded from BOTH early & top movers
        "GDEV": _snap(
            25.00, 20.50, 500_000.0, 150_000.0, dvwap=21.35, bid=24.96, ask=25.04
        ),  # +17.10% over VWAP > +12% cap -> excluded from EARLY_STAGE_IGNITION
        "CLNA": _snap(
            10.50, 9.50, 600_000.0, 2_000_000.0, dvwap=10.00, bid=10.49, ask=10.51
        ),  # +10.53%, +5.0% VWAP, 19.0 bps spread, ADV_20=200k (vs 2M spike prev_vol)
        "VIXY": _snap(18.26, 20.00, 1_500_000.0, 2_000_000.0, dvwap=18.50, bid=18.25, ask=18.27),
        "SPY": _snap(605.0, 600.0, 20_000_000.0, 50_000_000.0, dvwap=603.0, bid=604.99, ask=605.01),
        "QQQ": _snap(515.0, 510.0, 15_000_000.0, 40_000_000.0, dvwap=513.0, bid=514.99, ask=515.01),
        "SOXX": _snap(230.0, 225.0, 2_000_000.0, 5_000_000.0, dvwap=228.0, bid=229.95, ask=230.05),
    }

    class _EmptyScreener:
        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(most_actives=[])

        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _CorpActions:
        def get_corporate_actions(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "reverse_splits": [
                        SimpleNamespace(
                            symbol="INLF",
                            old_rate=16.0,
                            new_rate=1.0,
                            ex_date=date(2026, 11, 27),
                        )
                    ],
                    "forward_splits": [],
                }
            )

    class _Trading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ") for s in snaps]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
            )

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = getattr(req, "symbol_or_symbols", ())
            syms = [syms] if isinstance(syms, str) else list(syms)
            return {s: snaps[s] for s in syms if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = getattr(req, "symbol_or_symbols", ())
            syms = [syms] if isinstance(syms, str) else list(syms)
            tf_str = str(getattr(req, "timeframe", "")).lower()
            out: dict[str, list[SimpleNamespace]] = {}
            if "day" in tf_str:
                for s in syms:
                    base_v = 200_000.0 if s == "CLNA" else 500_000.0
                    out[s] = [
                        SimpleNamespace(
                            timestamp=datetime(2026, 11, 10 + i, 16, 0, tzinfo=ny).astimezone(UTC),
                            open=10.0,
                            high=10.5,
                            low=9.5,
                            close=10.0,
                            volume=base_v,
                        )
                        for i in range(10)
                    ]
                return SimpleNamespace(data=out)
            for s in syms:
                if s not in snaps:
                    continue
                px = float(snaps[s].latest_trade.price)
                out[s] = [
                    SimpleNamespace(
                        timestamp=now_rth - timedelta(minutes=15 - i),
                        open=px * 0.995,
                        high=px * 1.002,
                        low=px * 0.992,
                        close=px,
                        volume=50_000.0,
                    )
                    for i in range(15)
                ]
            return SimpleNamespace(data=out)

    sc = ExtremeMoverScanner(
        screener_client=_EmptyScreener(),
        data_client=_Data(),
        trading_client=_Trading(),
        corp_actions_client=_CorpActions(),
        pin_symbols=("SPY", "QQQ", "SOXX"),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "uni.json",
        split_cache_path=tmp_path / "splits.json",
        adv20_cache_path=tmp_path / "adv20.json",
    )
    doc = sc.scan(top_k=10, now_utc=now_rth)
    full_top = {r["symbol"]: r for r in doc["full_market_top_movers"]}
    early_syms = {r["symbol"] for r in doc["early_stage_ignition_movers"]}

    # INLF reverse-split adjusted: -6.98% (NOT +1388%), split_adjusted=True, NOT #1!
    assert "INLF" in full_top
    assert full_top["INLF"]["split_adjusted"] is True
    assert full_top["INLF"]["split_factor"] == pytest.approx(16.0)
    assert full_top["INLF"]["daily_change_pct"] == pytest.approx(-6.98, abs=0.05)
    assert doc["full_market_top_movers"][0]["symbol"] != "INLF"

    # FIEE (1163 bps spread) excluded from BOTH full_market_top_movers and early_stage_ignition!
    assert "FIEE" not in full_top
    assert "FIEE" not in early_syms

    # GDEV (+17.1% over VWAP) excluded from early_stage_ignition, while CLNA passes with ADV_20!
    assert "GDEV" not in early_syms
    assert "CLNA" in early_syms
    assert full_top["CLNA"]["adv_20"] == pytest.approx(200_000.0)
    assert full_top["CLNA"]["rvol_baseline_source"] == "adv_20_median_split_adj"
    assert full_top["CLNA"]["spread_bps"] == pytest.approx(19.0, abs=0.2)

    # VIXY proxy populated in macro_regime
    macro = doc["macro_regime"]
    assert macro["vix_proxy_symbol"] == "VIXY"
    assert macro["vix_proxy_daily_pct"] == pytest.approx(-8.7, abs=0.05)
    assert macro["vix_available"] is True

    from tests.test_scanner_feedback_policy_snapshot import check_session_publications

    check_session_publications(tmp_path, subtests)


def test_24x5_calibrated_guard_rth_fast_sell_restart_rehydration_and_closed_preset_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify calibrated Guard floors, RTH fast-sell exit, off-hours rehydration & CLOSED bundle."""
    import time as _time

    from alpaca.trading.enums import OrderSide as _OrderSide

    from tier0_sota.live.paper_farm import SESSIONS_24X5, load_armed_supervised_stops_duckdb
    from tier0_sota.live.runner import reconcile_staged_tv_presets_for_engine

    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    now = datetime(2026, 10, 15, 14, 0, tzinfo=UTC)  # 10:00 ET RTH

    # 1. Calibrated per_symbol_min_trailing_pct persists on Guard across adoption, ticks & snapshot.
    class _AdoptBroker(_FakeTradingClient):
        def __init__(self, *, has_pos: bool = True) -> None:
            super().__init__(shortable=True, etb=True)
            self.canceled_ids: list[str] = []
            self.submitted_stops: list[Any] = []
            self._pos = (
                SimpleNamespace(
                    symbol="DELL",
                    qty="10",
                    qty_available="10",
                    side="long",
                    avg_entry_price="100.00",
                    current_price="100.00",
                )
                if has_pos
                else None
            )

        def get_all_positions(self) -> list[Any]:
            return [self._pos] if self._pos is not None else []

        def get_open_position(self, symbol: str) -> Any:
            if self._pos is not None and symbol == "DELL":
                return self._pos
            raise APIError(json.dumps({"message": "not found"}))

        def get_orders(self, _req: Any = None) -> list[Any]:
            return []

        def submit_order(self, req: object) -> SimpleNamespace:
            oid = f"ord-{len(self.submitted_stops) + 1}"
            rec = SimpleNamespace(
                id=oid,
                client_order_id=getattr(req, "client_order_id", oid),
                symbol=getattr(req, "symbol", "DELL"),
                side=getattr(req, "side", _OrderSide.SELL),
                status=SimpleNamespace(value="new"),
                stop_price=str(getattr(req, "stop_price", "")) or None,
                limit_price=str(getattr(req, "limit_price", "")) or None,
                filled_qty="0",
                replaced_by=None,
            )
            self.submitted_stops.append(req)
            self.confirmed[oid] = rec
            return rec

        def get_order_by_id(self, order_id: str, *_args: Any, **_kwargs: Any) -> Any:
            return self.confirmed[order_id]

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            if order_id in self.confirmed:
                self.confirmed[order_id].status = SimpleNamespace(value="canceled")

    pa1_broker = _AdoptBroker(has_pos=True)
    clients = {
        "ALPACA_PA1": pa1_broker,
        "ALPACA_PA2": _AdoptBroker(has_pos=False),
        "ALPACA_PA3": _AdoptBroker(has_pos=False),
    }
    farm = PaperFarmCoordinator(tmp_path / "cal_farm", alpaca_clients=clients)
    guards: dict[str, execution.Guard] = {}
    adopted = execution.adopt_unmanaged_broker_positions(
        farm,
        guards,
        session="PRE_MARKET",
        movers_by_symbol={"DELL": {"natr_pct": 0.012, "spread_bps": 4.0}},
        calibration_trails={"DELL": 0.005723},
        now_utc=now,
    )
    assert len(adopted) == 1
    dell_guard = guards["DELL"]
    assert dell_guard.calibrated_min_trailing_pct == Decimal("0.005723")
    assert dell_guard.non_noise_min_trail_pct == Decimal("0.005723")
    snap = dell_guard.to_position_snapshot("PRE_MARKET")
    assert snap["min_trailing_pct"] == pytest.approx(0.005723)
    assert snap["calibrated_min_trailing_pct"] == pytest.approx(0.005723)

    # Tick in PRE_MARKET must NOT overwrite calibrated non_noise_min_trail_pct!
    dell_guard.on_price(Decimal("100.80"), "PRE_MARKET")
    assert dell_guard.non_noise_min_trail_pct == Decimal("0.005723")
    assert dell_guard.stop > dell_guard.initial

    # 2. Restart rehydration: restore_guards reloads ARMED supervised stops from DuckDB, and
    #    an RTH->AFTER_HOURS ratchet synthesizes & persists a supervised stop record.
    pa1_lane = farm.lanes["ALPACA_PA1"]
    assert dell_guard.client_id in pa1_lane.supervised_stops
    rehydrated = load_armed_supervised_stops_duckdb(pa1_lane.duckdb_path)
    assert dell_guard.client_id in rehydrated
    assert rehydrated[dell_guard.client_id].stop_price == dell_guard.stop
    pa1_lane.supervised_stops.clear()
    restored = execution.restore_guards(
        farm,
        positions={"ALPACA_PA1": {"DELL": pa1_broker._pos}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        existing_guards=guards,
    )
    assert "DELL" in restored
    assert dell_guard.client_id in pa1_lane.supervised_stops
    assert restored["DELL"].calibrated_min_trailing_pct == Decimal("0.005723")

    # RTH-entered guard transitioning to AFTER_HOURS synthesizes ARMED supervised stop on ratchet.
    rth_parent = SimpleNamespace(
        id="rth-to-ah-1",
        client_order_id="cid-rth-ah",
        symbol="NVDA",
        status=SimpleNamespace(value="filled"),
        filled_qty="5",
        filled_avg_price="100.00",
        legs=[],
        submitted_at=now,
    )
    rth_guard = execution.Guard(
        lane=farm.lanes["ALPACA_PA2"],
        client_id="cid-rth-ah",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.012"),
        entered_session="RTH",
        triggered=False,
        parent=rth_parent,
        calibrated_min_trailing_pct=Decimal("0.0040"),
    )
    monkeypatch.setattr(rth_guard, "save", lambda: None)
    assert "rth-to-ah-1" not in farm.lanes["ALPACA_PA2"].supervised_stops
    rth_guard.on_price(Decimal("101.20"), "AFTER_HOURS")
    assert "rth-to-ah-1" in farm.lanes["ALPACA_PA2"].supervised_stops
    ah_sup = farm.lanes["ALPACA_PA2"].supervised_stops["rth-to-ah-1"]
    assert ah_sup.session == "AFTER_HOURS"
    assert ah_sup.protective_stop_mode == "COLLARED_STOP_LIMIT_SUPERVISED"
    assert ah_sup.stop_limit_price < ah_sup.stop_price

    # 3. RTH fast-sell non-noise reversal above lagging broker child stop must NOT be swallowed.
    lag_child = SimpleNamespace(
        id="child-lag-1",
        symbol="DELL",
        side=_OrderSide.SELL,
        status=SimpleNamespace(value="new"),
        stop_price="100.20",
        filled_qty="0",
        replaced_by=None,
    )
    pa1_broker.confirmed["child-lag-1"] = lag_child
    rth_fast_guard = execution.Guard(
        lane=pa1_lane,
        client_id="cid-fast-rth",
        symbol="DELL",
        side="LONG",
        initial=Decimal("99.00"),
        stop=Decimal("100.20"),
        natr=Decimal("0.010"),
        entered_session="RTH",
        triggered=False,
        parent=SimpleNamespace(
            id="cid-fast-rth",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="100.00",
            legs=[lag_child],
            submitted_at=now,
        ),
        child=lag_child,
        peak_favorable_px=Decimal("102.00"),
        fast_sell_armed=True,
        calibrated_min_trailing_pct=Decimal("0.0030"),
        _synthetic_parent=True,
    )
    monkeypatch.setattr(rth_fast_guard, "save", lambda: None)
    rth_fast_guard.checked = _time.monotonic()  # skip pre-fetch
    rth_fast_guard.on_price(Decimal("101.50"), "RTH")  # 49 bps pullback >= 30 bps, > 100.20 child!
    assert rth_fast_guard.triggered is True
    assert "child-lag-1" in pa1_broker.canceled_ids

    # 4. Weekend/CLOSED prior_close fallback populates 4-session presets while keeping entry held.
    closed_scan = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now.isoformat(),
        "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
        "entries": [
            {
                "symbol": "SOXL",
                "exchange": "AMEX",
                "rank": 1,
                "watch_tier": "PINNED_STANDBY",
                "potential_category": "PINNED_STANDBY",
                "session": "CLOSED",
                "side": "BUY",
                "last_price": 0.0,
                "prior_close": 32.02,
                "natr_pct": 0.018,
                "min_trailing_pct": 0.0045,
                "extreme_mover_eligible": False,
            }
        ],
    }
    closed_bundle = build_live_lane_preset_bundle(closed_scan)
    soxl_b = closed_bundle["top_potential_symbols"][0]
    assert soxl_b["entry_eligible"] is False
    assert soxl_b["entry_hold_reason"] == "SESSION_CLOSED"
    assert set(soxl_b["session_order_presets"]) == set(SESSIONS_24X5)
    assert soxl_b["min_trailing_pct"] == pytest.approx(0.0054)
    assert soxl_b["fast_sell_non_noise_reverse_trigger"] is not None

    # 5. reconcile_staged_tv_presets_for_engine honors calibrated min_trailing_pct.
    pack_dir = tmp_path / "cal_farm" / "tv_sota_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    (pack_dir / "staged_tv_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "semi_auto_confirmed": False,
                "presets": [
                    {
                        "alert_id": "abcd1234abcd1234",
                        "symbol": "DELL",
                        "side": "BUY",
                        "qty": 1,
                        "venue": "ALPACA",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "session": "PRE_MARKET",
                        "trigger_price": 100.0,
                        "natr_pct": 0.012,
                        "min_trailing_pct": 0.005723,
                        "semi_auto_confirmed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    coord_doc = reconcile_staged_tv_presets_for_engine(
        tmp_path / "cal_farm",
        farm,
        "PRE_MARKET",
        movers_doc={
            "entries": [{"symbol": "DELL", "spread_bps": 4.0, "min_trailing_pct": 0.005723}]
        },
    )
    dec = coord_doc["coordination_decisions"][0]
    assert dec["non_noise_trail_spec"]["non_noise_min_trail_pct"] == pytest.approx(0.005723)
    assert dec["nautilus_sandbox_parity"]["non_noise_min_trail_pct"] == pytest.approx(0.005723)


def test_live_tier1_unprotected_share_gauges_and_retired_plotly_dict(tmp_path: Path) -> None:
    """Read-only Tier-1 manifest drives Prometheus/OTel gauges cleanly; legacy Plotly retired."""
    import json

    from tier0_sota.live.performance import record_paper_farm_telemetry

    # Without an observer, coverage and even the number of open positions are unknown.
    m_absent = aggregate_paper_farm_performance(tmp_path)
    assert m_absent["live_tier1_telemetry"]["present"] is False
    assert m_absent["live_tier1_telemetry"]["unprotected_shares_count"] is None
    assert m_absent["live_tier1_telemetry"]["extended_hours_protected_ratio"] is None
    assert m_absent["live_tier1_telemetry"]["all_shares_protected"] is None
    assert "data" not in m_absent["finos_openbb"]
    assert "layout" not in m_absent["finos_openbb"]
    tel_absent = record_paper_farm_telemetry(m_absent)
    assert "tier0_live_telemetry_present 0.0" in tel_absent["prometheus_text"]
    assert "tier0_live_unprotected_shares_count NaN" in tel_absent["prometheus_text"]
    assert "tier0_live_extended_hours_protected_ratio NaN" in tel_absent["prometheus_text"]
    assert "tier0_live_open_positions_count NaN" in tel_absent["prometheus_text"]
    assert "tier0_live_all_shares_protected NaN" in tel_absent["prometheus_text"]

    from datetime import timedelta

    from tests.test_item736_pr319_prom_mntz_finos_openbb import _collect_otel_points

    # Sunday before the overnight open. The observer's claimed session must be overridden.
    observed = datetime(2026, 11, 29, 7, 12, 17, tzinfo=UTC)
    # 2. Live Tier-1 manifest with 1 unprotected share & 0 extended-hours stop shares.
    tier1_path = tmp_path / "live_account_tier1_telemetry_manifest.json"
    tier1_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "generated_at_utc": observed.isoformat(),
                "active_session": "OVERNIGHT",
                "read_only": True,
                "live_execution_enabled": False,
                "live_open_positions_count": 2,
                "live_total_open_shares": 19,
                "live_protected_shares_count": 18,
                "live_unprotected_shares_count": 1,
                "all_live_shares_protected": False,
                "open_positions": [
                    {
                        "symbol": "ANT",
                        "qty": 9,
                        "protected_shares": 8,
                        "unprotected_shares": 1,
                        "extended_hours_protective_stop_shares": 0,
                    },
                    {
                        "symbol": "NVDA",
                        "qty": 10,
                        "protected_shares": 10,
                        "unprotected_shares": 0,
                        "extended_hours_protective_stop_shares": 0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.object(performance, "datetime", wraps=datetime) as clock:
        clock.now.return_value = observed + timedelta(seconds=30)
        m_gap = aggregate_paper_farm_performance(tmp_path)
        clock.now.return_value = observed + timedelta(seconds=65)
        tel_gap = record_paper_farm_telemetry(m_gap)
        clock.now.return_value = observed + timedelta(seconds=181)
        _, expired = performance.export_prometheus_metrics(m_gap)
        points = _collect_otel_points(m_gap)
        aged = performance._collect_live_tier1_telemetry(tmp_path)
    t1 = m_gap["live_tier1_telemetry"]
    assert t1["present"] is True
    assert t1["observer_reported_session"] == "OVERNIGHT"
    assert t1["active_session"] == "CLOSED"
    assert t1["open_positions_count"] == 2
    assert t1["unprotected_shares_count"] == 1.0
    assert t1["extended_hours_protected_ratio"] == 0.0
    assert t1["all_shares_protected"] is False

    prom_txt = tel_gap["prometheus_text"]
    assert "tier0_live_telemetry_present 1.0" in prom_txt
    assert "tier0_live_unprotected_shares_count 1.0" in prom_txt
    assert "tier0_live_extended_hours_protected_ratio 0.0" in prom_txt
    assert "tier0_live_open_positions_count 2.0" in prom_txt
    assert "tier0_live_all_shares_protected 0.0" in prom_txt
    assert {
        "tier0.live.unprotected_shares_count",
        "tier0.live.extended_hours_protected_ratio",
        "tier0.live.open_positions_count",
        "tier0.live.all_shares_protected",
        "tier0.live.position.unprotected_shares",
    }.issubset(set(tel_gap["otel_metric_names"]))
    assert "tier0.live.position.rule612_compliant" not in tel_gap["otel_metric_names"]
    assert "tier0_live_position_rule612_compliant{" not in prom_txt
    assert 'tier0_live_position_unprotected_shares{side="LONG",symbol="ANT"} 1.0' in prom_txt
    assert 'tier0_live_position_unprotected_shares{side="LONG",symbol="NVDA"} 0.0' in prom_txt

    assert "tier0_live_unprotected_shares_count 1.0" in expired
    assert "tier0_live_extended_hours_protected_ratio 0.0" in expired
    assert "tier0_live_open_positions_count 2.0" in expired
    assert 'tier0_live_position_unprotected_shares{side="LONG",symbol="ANT"} 1.0' in expired
    assert 'symbol="NVDA"' not in expired
    assert "tier0_live_telemetry_stale 1.0" in expired
    assert "tier0_live_telemetry_present 0.0" in expired
    assert points["tier0.live.position.unprotected_shares"] == [
        ({"symbol": "ANT", "side": "LONG"}, 1.0)
    ]
    assert aged["unprotected_shares_count"] == 1 and aged["stale"] is True
    assert aged["all_shares_protected"] is False
    assert [p["symbol"] for p in aged["open_positions"]] == ["ANT"]

    # An incomplete row set cannot establish a flat account or complete coverage.
    tier1_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "live_open_positions_count": 1,
                "open_positions": [],
            }
        )
    )
    partial = aggregate_paper_farm_performance(tmp_path)["live_tier1_telemetry"]
    assert partial["open_positions_count"] == 1
    assert partial["all_shares_protected"] is None
    assert partial["unprotected_shares_count"] is None

    tier1_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "live_open_positions_count": 0,
                "open_positions": [],
            }
        )
    )
    flat = aggregate_paper_farm_performance(tmp_path)["live_tier1_telemetry"]
    assert flat["unprotected_shares_count"] == 0
    assert flat["all_shares_protected"] is True


def test_persymbol_bounded_prometheus_and_otel_cardinality_cap(tmp_path: Path) -> None:
    """Bounded per-symbol Sim/Paper/TCA/Calibration gauges cap core symbols at <=100."""
    import json

    from tier0_sota.live.performance import (
        MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS,
        record_paper_farm_telemetry,
    )

    assert MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS == 100
    catalog = [
        {"value": f"SYM{i:03d}", "has_tearsheet": True, "in_full_prewall_60": True}
        for i in range(130)
    ]
    core_rows = [
        {
            "symbol": f"SYM{i:03d}",
            "strategy_id": "NAUTILUS_PREWALL_60D",
            "arm_id": "default_tight",
            "leg": "COMBINED",
            "year_regime": "2026_PREWALL_LE_1015",
            "net_pnl_usd": float(i),
            "win_rate": 0.55,
            "profit_factor": 1.4,
            "trades_count": 5,
            "trailing_ratchets": 2,
            "max_lock_tier_max": 2,
        }
        for i in range(130)
    ]
    (tmp_path / "persymbol_e2e_2020_2026_manifest.json").write_text(
        json.dumps(
            {
                "symbol_catalog": catalog,
                "core_symbol_rows": core_rows,
                "postwall_paper_tca_by_symbol": {
                    "NVDA": {
                        "fills_count": 4,
                        "mean_is_bps": 3.5,
                        "p95_is_bps": 6.2,
                        "mean_markout_60s_bps": 4.1,
                    }
                },
                "per_symbol_trailing_and_risk": {
                    "NVDA": {"rth_min_trailing_pct": 0.0018, "overnight_min_trailing_pct": 0.0028}
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tca_parity_reconciliation_manifest.json").write_text(
        json.dumps(
            {
                "strata": [
                    {
                        "symbol": "NVDA",
                        "leg": "LONG",
                        "session_bucket": "RTH",
                        "notional_usd": 10000.0,
                        "slippage_bps_drift": -1.2,
                        "fill_rate_drift": 0.02,
                        "parity_within_2x_envelope": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    m = aggregate_paper_farm_performance(tmp_path)
    assert m["persymbol_telemetry"]["core_symbols_count"] == 100
    tel = record_paper_farm_telemetry(m)
    prom = tel["prometheus_text"]
    assert 'tier0_persymbol_paper_fills_count{symbol="NVDA"} 4.0' in prom
    assert (
        'tier0_persymbol_tca_within_2x_envelope{leg="LONG",session_bucket="RTH",symbol="NVDA"} 1.0'
        in prom
    )
    assert 'tier0_persymbol_calibrated_min_trailing_pct{session="RTH",symbol="NVDA"} 0.0018' in prom
    assert 'symbol="SYM099"' in prom
    assert 'symbol="SYM100"' not in prom
    assert {
        "tier0.persymbol.paper.fills_count",
        "tier0.persymbol.tca.slippage_drift_bps",
        "tier0.persymbol.sim.net_pnl_usd",
        "tier0.persymbol.calibrated_min_trailing_pct",
    }.issubset(set(tel["otel_metric_names"]))


def test_paper_farm_active_ready_rpm_excludes_unready_ibkr(tmp_path: Path) -> None:
    """Unready IBKR (:4002) must NOT count toward active_ready_rpm while keeping configured RPM."""
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path, alpaca_clients=clients, alpaca_rate_budget_max_rpm=1000)

    # 1. IBKR status unready -> configured=6000, active_ready_rpm=3000 (3x1000 Alpaca only).
    coord.ibkr.write_status(gateway_ready=False, equity=None, tcp_reachable=True)
    h_unready = coord.venue_order_handles(session="RTH")
    assert h_unready["ibkr_gateway_ready"] is False
    assert h_unready["configured_max_rpm"] == 6000
    assert h_unready["combined_max_rpm"] == 6000
    assert h_unready["active_ready_rpm"] == 3000
    assert h_unready["active_ready_exit_reserve_rpm"] == 300
    assert h_unready["per_account"]["IBKR_DU_4002"]["ready"] is False
    assert h_unready["per_account"]["IBKR_DU_4002"]["active_ready_rpm"] == 0

    for lane in coord.lanes.values():
        lane.write_status(equity=100_000.0, session="RTH")
    perf_unready = aggregate_paper_farm_performance(tmp_path)
    assert perf_unready["configured_max_rpm"] == 6000
    assert perf_unready["active_ready_rpm"] == 3000
    assert perf_unready["summary"]["active_ready_rpm"] == 3000
    assert perf_unready["summary"]["ibkr_gateway_ready"] is False

    # 2. IBKR handshake verified -> configured=6000, active_ready_rpm=6000.
    coord.ibkr.write_status(gateway_ready=True, equity=250_000.0, tcp_reachable=True)
    h_ready = coord.venue_order_handles(session="RTH")
    assert h_ready["ibkr_gateway_ready"] is True
    assert h_ready["configured_max_rpm"] == 6000
    assert h_ready["active_ready_rpm"] == 6000
    assert h_ready["active_ready_exit_reserve_rpm"] == 600
    assert h_ready["per_account"]["IBKR_DU_4002"]["ready"] is True
    assert h_ready["per_account"]["IBKR_DU_4002"]["active_ready_rpm"] == 3000

    perf_ready = aggregate_paper_farm_performance(tmp_path)
    assert perf_ready["configured_max_rpm"] == 6000
    assert perf_ready["active_ready_rpm"] == 6000
    assert perf_ready["summary"]["active_ready_rpm"] == 6000


def test_execution_transition_flushes_and_nonblocking_valkey_pubsub() -> None:
    """Execution transitions flush immediately (<3s steady-state) and publish via Valkey RESP."""
    import asyncio
    import json
    import threading
    from types import SimpleNamespace

    from tier0_sota.live.execution import (
        STEADY_STATE_REPORT_INTERVAL_SECS,
        ValkeyExecutionPublisher,
        build_valkey_execution_payload,
        compute_execution_transition_signature,
        encode_resp_publish,
        should_flush_execution_report,
    )

    assert STEADY_STATE_REPORT_INTERVAL_SECS == 3.0

    # 1. Immediate transition flushes on lock_tier / fast_sell / stop_replace / reverse / fill.
    lane_stub = SimpleNamespace(
        account="ALPACA_PA1",
        counters={"entries": 1, "fills": 1, "stop_replaces": 0, "fast_sells": 0},
    )
    guard_stub = SimpleNamespace(
        lane=lane_stub,
        side="LONG",
        lock_tier=0,
        stop=Decimal("98.50"),
        triggered=False,
        reverse_flatten=False,
        fast_sell_armed=False,
        peak_reverse_armed=False,
        exit_repeg_count=0,
        reverse_candidate=None,
        reentry_eligible_after_utc=None,
        parent=SimpleNamespace(filled_qty="10"),
        child=SimpleNamespace(id="stop-1", stop_price="98.50"),
    )
    sig0 = compute_execution_transition_signature(
        status="SUPERVISING",
        entry_fault=False,
        guards={"NVDA": guard_stub},
        pending_reverses={},
        reentry_cooldowns={},
        lanes={"ALPACA_PA1": lane_stub},
    )
    assert should_flush_execution_report(
        transition_sig=sig0, previous_transition_sig=sig0, elapsed_secs=0.5
    ) == (False, "THROTTLED")
    assert should_flush_execution_report(
        transition_sig=sig0, previous_transition_sig=sig0, elapsed_secs=3.0
    ) == (True, "HEARTBEAT")

    # Mutating lock_tier or fast_sell_armed or stop_replaces or reverse_flatten flushes at t=0.05s.
    guard_stub.lock_tier = 1
    guard_stub.fast_sell_armed = True
    lane_stub.counters["stop_replaces"] = 1
    sig1 = compute_execution_transition_signature(
        status="SUPERVISING",
        entry_fault=False,
        guards={"NVDA": guard_stub},
        pending_reverses={"NVDA": object()},
        reentry_cooldowns={},
        lanes={"ALPACA_PA1": lane_stub},
    )
    assert should_flush_execution_report(
        transition_sig=sig1, previous_transition_sig=sig0, elapsed_secs=0.05
    ) == (True, "STATE_TRANSITION")

    # 2. RESP2 wire format & OpenBB /ws/live_positions `rows` contract check.
    wire = encode_resp_publish("tier0:live:execution", '{"ok":true}')
    assert wire == b'*3\r\n$7\r\nPUBLISH\r\n$20\r\ntier0:live:execution\r\n$11\r\n{"ok":true}\r\n'

    active_snap = {
        "status": "SUPERVISING",
        "event_type": "STATE_TRANSITION",
        "active_session": "RTH",
        "generated_at_utc": "2026-11-29T07:55:00+00:00",
        "active_positions": [
            {
                "symbol": "nvda",
                "account": "alpaca_pa1",
                "side": "LONG",
                "qty": 10.0,
                "lock_tier": 2,
                "fast_sell_armed": True,
            }
        ],
    }
    norm_active = build_valkey_execution_payload(active_snap)
    assert len(norm_active["rows"]) == 1
    assert norm_active["rows"][0]["row_id"] == "POS:ALPACA_PA1:NVDA"
    assert norm_active["rows"][0]["row_kind"] == "ACTIVE_POSITION"
    assert norm_active["rows"][0]["lock_tier"] == 2
    assert norm_active["rows"][0]["paper_only"] is True
    assert norm_active["rows"][0]["live_execution_enabled"] is False

    flat_snap = {
        "status": "SUPERVISING",
        "event_type": "HEARTBEAT",
        "active_session": "RTH",
        "generated_at_utc": "2026-11-29T07:55:03+00:00",
        "active_positions": [],
        "rate_budget_live_rpm": {
            "per_account": {
                "ALPACA_PA1": {"lane_id": "L1_ORB_BURST", "used_rpm_60s": 4, "max_rpm": 1000}
            }
        },
    }
    norm_flat = build_valkey_execution_payload(flat_snap)
    assert len(norm_flat["rows"]) == 1
    assert norm_flat["rows"][0]["row_id"] == "ACCT:ALPACA_PA1"
    assert norm_flat["rows"][0]["row_kind"] == "ACCOUNT_STATUS"

    # 3. Live non-blocking loopback RESP publish against an ephemeral local asyncio server.
    received: list[bytes] = []
    ready = threading.Event()
    stop_srv = threading.Event()
    port_holder: list[int] = []

    async def _run_fake_valkey() -> None:
        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            data = await asyncio.wait_for(reader.read(4096), timeout=1.0)
            received.append(data)
            writer.write(b":1\r\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(_handle, "127.0.0.1", 0)
        sock = server.sockets[0]
        port_holder.append(int(sock.getsockname()[1]))
        ready.set()
        async with server:
            while not stop_srv.is_set():
                await asyncio.sleep(0.02)

    srv_thread = threading.Thread(target=lambda: asyncio.run(_run_fake_valkey()), daemon=True)
    srv_thread.start()
    assert ready.wait(timeout=2.0)

    pub = ValkeyExecutionPublisher(
        host="127.0.0.1", port=port_holder[0], channel="tier0:live:execution", enabled=True
    )
    try:
        assert pub.publish(active_snap) is True
        pub.flush(timeout_s=2.0)
        assert pub.published_count == 1
        assert pub.failed_count == 0
    finally:
        pub.close()
        stop_srv.set()
        srv_thread.join(timeout=2.0)

    assert len(received) == 1
    assert b"tier0:live:execution" in received[0]
    payload_str = received[0].decode("utf-8").splitlines()[-1]
    parsed_wire = json.loads(payload_str)
    assert parsed_wire["event_type"] == "STATE_TRANSITION"
    assert parsed_wire["rows"][0]["row_id"] == "POS:ALPACA_PA1:NVDA"

    # 4. Unreachable Valkey degrades silently with zero exceptions.
    closed_pub = ValkeyExecutionPublisher(
        host="127.0.0.1",
        port=port_holder[0],
        channel="tier0:live:execution",
        enabled=True,
        timeout_s=0.1,
    )
    try:
        assert closed_pub.publish({"status": "SUPERVISING"}) is True
        closed_pub.flush(timeout_s=1.0)
        assert closed_pub.failed_count >= 1
    finally:
        closed_pub.close()


@pytest.mark.usefixtures("last_closes_in_time")
def test_overnight_scanner_backfills_96h_regime_warmup_without_polluting_session_bars() -> None:
    from datetime import timedelta

    from alpaca.data.enums import DataFeed

    from tier0_sota.discovery import WARMUP_BARS

    # Sunday 2026-11-29 20:15 ET == 2026-11-30 01:15 UTC (OVERNIGHT BOATS session).
    now_utc = datetime(2026, 11, 30, 1, 15, tzinfo=UTC)
    last_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)
    on_start = last_open - timedelta(minutes=14)
    assert WARMUP_BARS > 15

    def _make_bars(
        start: datetime, count: int, base_px: float, step: float, vol: float
    ) -> list[SimpleNamespace]:
        return [
            _make_ts_bar(
                start + timedelta(minutes=i),
                base_px + i * step,
                base_px + (i + 1) * step,
                vol,
            )
            for i in range(count)
        ]

    # 15-bar current OVERNIGHT session slice (< WARMUP_BARS)
    session_bars = {
        "SPY": _make_bars(on_start, 15, 600.0, 0.05, 10_000.0),
        "QQQ": _make_bars(on_start, 15, 500.0, 0.05, 10_000.0),
        "SOXX": _make_bars(on_start, 15, 220.0, 0.02, 8_000.0),
        "NVDA": _make_bars(on_start, 15, 130.0, 0.52, 10_000.0),  # +6.0% over 15 bars
    }
    expected_spy_session_pct = round(((600.75 / 600.0) - 1.0) * 100.0, 3)
    expected_nvda_bmv = round(((137.8 / 130.0) - 1.0) * 100.0, 2)
    expected_nvda_dollar_vol = round(137.8 * (15 * 10_000.0), 2)

    # 96h causal warmup history (120 prior BOATS overnight bars + 15 Sunday OVERNIGHT bars)
    prior_boats_start = datetime(2026, 11, 27, 1, 0, tzinfo=UTC)  # Thu 20:00 ET BOATS
    warmup_bars = {
        "SPY": _make_bars(prior_boats_start, 120, 592.0, 0.06, 15_000.0) + session_bars["SPY"],
        "QQQ": _make_bars(prior_boats_start, 120, 492.0, 0.06, 15_000.0) + session_bars["QQQ"],
        "SOXX": _make_bars(prior_boats_start, 120, 215.0, 0.04, 12_000.0) + session_bars["SOXX"],
    }

    class _OvernightWarmupData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(req, "2026-11-27", {"NVDA": 130})

        def __init__(self) -> None:
            self.bar_requests: list[Any] = []

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            self.bar_requests.append(req)
            if (req.end - req.start) >= timedelta(hours=96):
                return SimpleNamespace(
                    data={
                        sym: warmup_bars[sym] for sym in req.symbol_or_symbols if sym in warmup_bars
                    }
                )
            return SimpleNamespace(data=dict(session_bars))

    data_client = _OvernightWarmupData()
    scanner = ExtremeMoverScanner(
        screener_client=None,
        data_client=data_client,
        trading_client=_FakeTradingClient(shortable=True, etb=True),
    )
    doc = scanner.scan(top_k=15, now_utc=now_utc)

    warmup_reqs = [r for r in data_client.bar_requests if (r.end - r.start) == timedelta(hours=96)]
    assert len(warmup_reqs) == 1
    w_req = warmup_reqs[0]
    assert w_req.feed == DataFeed.BOATS
    w_end = w_req.end.replace(tzinfo=UTC) if w_req.end.tzinfo is None else w_req.end
    assert w_end <= last_open
    assert set(w_req.symbol_or_symbols) == {"SPY", "QQQ", "SOXX"}

    assert doc["macro_regime"]["regime"] == 1
    assert doc["macro_regime"]["regime_label"] == "BULL"
    assert doc["macro_regime"]["spy_session_pct"] == pytest.approx(expected_spy_session_pct)

    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert by_sym["NVDA"]["dollar_vol"] == pytest.approx(expected_nvda_dollar_vol)
    assert by_sym["NVDA"]["intraday_window_pct"] == pytest.approx(expected_nvda_bmv)


@pytest.mark.usefixtures("last_closes_in_time")
def test_early_session_causal_mean_true_range_initializes_natr_under_14_bars() -> None:
    from datetime import timedelta

    # Sunday 2026-11-29 20:15 ET == 2026-11-30 01:15 UTC (OVERNIGHT BOATS session).
    now_utc = datetime(2026, 11, 30, 1, 15, tzinfo=UTC)
    last_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)
    bench_start = last_open - timedelta(minutes=44)
    nvda_start = last_open - timedelta(minutes=5)

    def _bar(
        ts: datetime, o: float, h: float, low_px: float, c: float, v: float
    ) -> SimpleNamespace:
        return SimpleNamespace(timestamp=ts, open=o, high=h, low=low_px, close=c, volume=v)

    nvda_6bars = [
        _bar(nvda_start + timedelta(minutes=0), 20.0, 21.0, 19.5, 20.5, 50_000.0),
        _bar(nvda_start + timedelta(minutes=1), 21.5, 22.5, 21.0, 22.0, 50_000.0),
        _bar(nvda_start + timedelta(minutes=2), 22.0, 22.4, 20.2, 20.5, 50_000.0),
        _bar(nvda_start + timedelta(minutes=3), 20.5, 21.5, 20.0, 21.0, 50_000.0),
        _bar(nvda_start + timedelta(minutes=4), 21.0, 22.8, 20.6, 22.4, 50_000.0),
        _bar(nvda_start + timedelta(minutes=5), 22.4, 24.2, 22.3, 24.0, 200_000.0),
    ]
    # True Ranges: [1.5, 2.0, 2.2, 1.5, 2.2, 1.9], mean = 11.3 / 6, close = 24.0
    expected_natr = (11.3 / 6.0) / 24.0

    amd_1bar = [_bar(last_open, 50.0, 52.0, 49.0, 51.0, 10_000.0)]
    pltr_2bar_with_flat = [
        _bar(last_open - timedelta(minutes=1), 50.0, 51.5, 49.5, 50.0, 10_000.0),  # TR = 2.0
        _bar(last_open, 50.0, 50.0, 50.0, 50.0, 10_000.0),  # flat bar, TR = 0.0
    ]
    bench_bars = {
        sym: [
            _make_ts_bar(
                bench_start + timedelta(minutes=i), 500.0 + i * 0.1, 500.1 + i * 0.1, 10_000.0
            )
            for i in range(45)
        ]
        for sym in ("SPY", "QQQ", "SOXX")
    }

    class _EarlyBarsData:
        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            return _dated_snapshots(req, "2026-11-27", {"NVDA": 20, "PLTR": 50, "AMD": 50})

        def get_stock_bars(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    **bench_bars,
                    "NVDA": nvda_6bars,
                    "AMD": amd_1bar,
                    "PLTR": pltr_2bar_with_flat,
                }
            )

    scanner = ExtremeMoverScanner(
        screener_client=None,
        data_client=_EarlyBarsData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
        pin_symbols=("AMD", "PLTR"),
    )
    doc = scanner.scan(top_k=15, now_utc=now_utc)
    by_sym = {e["symbol"]: e for e in doc["entries"]}

    assert by_sym["NVDA"]["extreme_mover_eligible"] is True
    assert by_sym["NVDA"]["natr_pct"] is not None
    assert by_sym["NVDA"]["natr_pct"] > 0.0
    assert by_sym["NVDA"]["natr_pct"] == pytest.approx(expected_natr, rel=1e-9)
    assert by_sym["PLTR"]["natr_pct"] == pytest.approx(1.0 / 50.0, rel=1e-9)
    assert by_sym["AMD"]["natr_pct"] is None


def test_alpaca_paper_lane_explicit_venue_profile_vs_explicit_rate_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota import risk as rk

    # 1. With TIER0_ALPACA_RPM=1000 in env, omitted rate_budget aligns to ALPACA_PAPER_200.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    lane_200 = AlpacaPaperLane(
        "ALPACA_PA1",
        tmp_path / "env1000_omitted_200",
        _FakeTradingClient(),
        CrossLaneSymbolLock(),
        venue_profile="ALPACA_PAPER_200",
    )
    assert lane_200.venue_profile == "ALPACA_PAPER_200"
    assert lane_200.rate_budget.max_rpm == 200
    assert lane_200.rate_budget.exit_reserve_rpm == 20
    assert type(lane_200.rate_budget) is rk.ProtectiveExitRateBudget

    # Explicit rate_budget > 200 with ALPACA_PAPER_200 must still fail closed.
    with pytest.raises(ValueError, match="requested_rpm=1000 outside"):
        AlpacaPaperLane(
            "ALPACA_PA1",
            tmp_path / "env1000_explicit_mismatch",
            _FakeTradingClient(),
            CrossLaneSymbolLock(),
            rate_budget=rk.ProtectiveExitRateBudget(1000),
            venue_profile="ALPACA_PAPER_200",
        )

    # 2. Even with TIER0_ALPACA_RPM unset, explicit rate_budget=1000 + ALPACA_PAPER_200 must raise.
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)
    with pytest.raises(ValueError, match="requested_rpm=1000 outside"):
        AlpacaPaperLane(
            "ALPACA_PA1",
            tmp_path / "envunset_explicit_mismatch",
            _FakeTradingClient(),
            CrossLaneSymbolLock(),
            rate_budget=rk.ProtectiveExitRateBudget(1000),
            venue_profile="ALPACA_PAPER_200",
        )
    lane_unset_200 = AlpacaPaperLane(
        "ALPACA_PA1",
        tmp_path / "envunset_omitted_200",
        _FakeTradingClient(),
        CrossLaneSymbolLock(),
        venue_profile="ALPACA_PAPER_200",
    )
    assert lane_unset_200.venue_profile == "ALPACA_PAPER_200"
    assert lane_unset_200.rate_budget.max_rpm == 200

    # 3. With TIER0_ALPACA_RPM=200 in env, omitted rate_budget + ALPACA_PAPER_1000 aligns to 1000,
    # while omitting both inherits env ALPACA_PAPER_200.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "200")
    lane_1000 = AlpacaPaperLane(
        "ALPACA_PA1",
        tmp_path / "env200_omitted_1000",
        _FakeTradingClient(),
        CrossLaneSymbolLock(),
        venue_profile="ALPACA_PAPER_1000",
    )
    assert lane_1000.venue_profile == "ALPACA_PAPER_1000"
    assert lane_1000.rate_budget.max_rpm == 1000
    assert lane_1000.rate_budget.exit_reserve_rpm == 100

    lane_env_200 = AlpacaPaperLane(
        "ALPACA_PA1",
        tmp_path / "env200_default",
        _FakeTradingClient(),
        CrossLaneSymbolLock(),
    )
    assert lane_env_200.venue_profile == "ALPACA_PAPER_200"
    assert lane_env_200.rate_budget.max_rpm == 200
    assert type(lane_env_200.rate_budget) is rk.ProtectiveExitRateBudget


def test_midpoint_asof_overnight_causal_boats_quote_and_trade_fallback() -> None:
    """Overnight BOATS tolerates 60s quotes / 300s trades; RTH stays strict 5s NBBO."""
    from datetime import timedelta

    from alpaca.data.enums import DataFeed

    from tier0_sota.live.runner import midpoint_asof

    overnight_ts = datetime(2026, 11, 30, 4, 39, 12, tzinfo=UTC)
    rth_ts = datetime(2026, 11, 30, 15, 30, 0, tzinfo=UTC)

    class _Data:
        def __init__(self, *, quotes=(), trades=()) -> None:
            self._quotes = list(quotes)
            self._trades = list(trades)
            self.quote_feeds: list[DataFeed] = []
            self.trade_feeds: list[DataFeed] = []

        def get_stock_quotes(self, req: Any) -> SimpleNamespace:
            self.quote_feeds.append(req.feed)
            return SimpleNamespace(data={"SNDK": self._quotes})

        def get_stock_trades(self, req: Any) -> SimpleNamespace:
            self.trade_feeds.append(req.feed)
            return SimpleNamespace(data={"SNDK": self._trades})

    # 1. Overnight 6.32s-old BOATS quote is strictly causal and accepted (<= 60s).
    d_quote = _Data(
        quotes=[
            SimpleNamespace(
                bid_price=90.52,
                ask_price=90.61,
                timestamp=overnight_ts - timedelta(seconds=6, microseconds=320_000),
            )
        ]
    )
    assert midpoint_asof(d_quote, "SNDK", overnight_ts) == Decimal("90.565")
    assert d_quote.quote_feeds == [DataFeed.BOATS]

    # 2. When overnight NBBO quote is absent, causal BOATS trade (<= 300s) breaks deadlock.
    d_trade = _Data(
        quotes=[],
        trades=[
            SimpleNamespace(price=90.55, timestamp=overnight_ts - timedelta(seconds=120)),
        ],
    )
    assert midpoint_asof(d_trade, "SNDK", overnight_ts) == Decimal("90.55")
    assert d_trade.trade_feeds == [DataFeed.BOATS]

    # 3. Anti-lookahead: future timestamps are rejected even if returned by a mocked client.
    d_future = _Data(
        quotes=[
            SimpleNamespace(
                bid_price=90.52,
                ask_price=90.61,
                timestamp=overnight_ts + timedelta(seconds=1),
            )
        ],
        trades=[SimpleNamespace(price=90.55, timestamp=overnight_ts + timedelta(seconds=1))],
    )
    assert midpoint_asof(d_future, "SNDK", overnight_ts) is None

    # 4. RTH stays strict: 6.32s quote is rejected and trade fallback never runs in RTH.
    d_rth_stale = _Data(
        quotes=[
            SimpleNamespace(
                bid_price=90.52,
                ask_price=90.61,
                timestamp=rth_ts - timedelta(seconds=6, microseconds=320_000),
            )
        ],
        trades=[SimpleNamespace(price=90.55, timestamp=rth_ts - timedelta(seconds=1))],
    )
    assert midpoint_asof(d_rth_stale, "SNDK", rth_ts) is None
    assert d_rth_stale.quote_feeds == [DataFeed.SIP]
    assert d_rth_stale.trade_feeds == []


def test_refresh_accounts_isolates_causal_quote_fault_without_hiding_integrity_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing causal exit quotes isolate per lane without hiding fail-closed integrity errors."""
    from tests.test_live_tiers import FaultInjectingAlpacaSim

    from tier0_sota.live import runner
    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES

    farm = PaperFarmCoordinator(
        tmp_path,
        alpaca_clients={
            acct: FaultInjectingAlpacaSim(session="OVERNIGHT") for acct in ALPACA_LANE_PROFILES
        },
    )
    seen_lanes: list[str] = []

    def _quote_fault_reconcile(lane: Any, _data: Any) -> int:
        seen_lanes.append(lane.account)
        if lane.account == "ALPACA_PA1":
            raise ValueError("Owned exit awaits a causal quote at broker submission")
        return 0

    monkeypatch.setattr(runner, "reconcile_fills", _quote_fault_reconcile)
    monkeypatch.setattr(runner, "refresh_markouts", lambda _lane, _data: None)
    now = datetime.now(UTC)
    runner.refresh_accounts(farm, now, "OVERNIGHT", publish=True, data_client=SimpleNamespace())
    assert set(seen_lanes) == set(farm.lanes)
    assert farm.lanes["ALPACA_PA1"].counters["reconcile_faults"] == 1
    assert (farm.manifest_dir / "paper_farm_ui").is_dir()

    def _integrity_fault(_lane: Any, _data: Any) -> int:
        raise ValueError("Short borrow evidence missing")

    monkeypatch.setattr(runner, "reconcile_fills", _integrity_fault)
    with pytest.raises(ValueError, match="Short borrow evidence missing"):
        runner.refresh_accounts(farm, now, "OVERNIGHT", publish=True, data_client=SimpleNamespace())


def test_overnight_scanner_core3_regime_tolerates_sparse_boats_spy_gap_up_to_10m() -> None:
    """Overnight BOATS SPY gap <= 10m keeps BULL core-3 regime; > 10m falls back fail-closed."""
    from datetime import timedelta

    now_utc = datetime(2026, 11, 27, 2, 30, tzinfo=UTC)  # 21:30 ET OVERNIGHT

    def _trend(end_at: datetime, base_px: float, step: float, vol: float) -> list[SimpleNamespace]:
        start = end_at - timedelta(minutes=44)
        return [
            _make_ts_bar(
                start + timedelta(minutes=i),
                base_px + i * step,
                base_px + (i + 1) * step,
                vol,
            )
            for i in range(45)
        ]

    class _Data:
        def __init__(self, spy_end: datetime) -> None:
            self._spy_end = spy_end

        def get_stock_bars(self, _req: object) -> SimpleNamespace:
            fresh_end = now_utc - timedelta(minutes=1)
            return SimpleNamespace(
                data={
                    "SPY": _trend(self._spy_end, 600.0, 0.12, 20_000.0),
                    "QQQ": _trend(fresh_end, 500.0, 0.12, 20_000.0),
                    "SOXX": _trend(fresh_end, 220.0, 0.06, 15_000.0),
                    "NVDA": _trend(fresh_end, 130.0, 0.15, 25_000.0),
                }
            )

        def get_stock_trades(self, _req: object) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading(_FakeTradingClient):
        def get_asset(self, symbol: str) -> SimpleNamespace:
            exch = "ARCA" if symbol in DEFAULT_PIN_SYMBOLS else "NASDAQ"
            return SimpleNamespace(
                symbol=symbol,
                shortable=True,
                easy_to_borrow=True,
                exchange=SimpleNamespace(value=exch),
            )

        def get_all_assets(self, _req: object) -> list[SimpleNamespace]:
            return [self.get_asset(s) for s in (*DEFAULT_PIN_SYMBOLS, "NVDA")]

    # 1. SPY lagging 6m behind last_open (<= 10m overnight tolerance) stays BULL.
    doc_ok = ExtremeMoverScanner(
        screener_client=None,
        data_client=_Data(now_utc - timedelta(minutes=7)),
        trading_client=_Trading(),
    ).scan(top_k=10, now_utc=now_utc)
    assert doc_ok["macro_regime"]["regime"] == 1
    assert doc_ok["macro_regime"]["regime_label"] == "BULL"
    assert doc_ok["macro_regime"]["regime_basis"] == "core_3_spy_qqq_soxx"

    # 2. SPY lagging 12m behind last_open (> 10m overnight tolerance) fails closed to NEUTRAL.
    doc_stale = ExtremeMoverScanner(
        screener_client=None,
        data_client=_Data(now_utc - timedelta(minutes=13)),
        trading_client=_Trading(),
    ).scan(top_k=10, now_utc=now_utc)
    assert doc_stale["macro_regime"]["regime"] == 0
    assert doc_stale["macro_regime"]["regime_label"] == "NEUTRAL"
    assert doc_stale["macro_regime"]["regime_basis"] == "insufficient_benchmarks"


@pytest.mark.usefixtures("last_closes_in_time")
def test_overnight_unanimous_green_tape_reconciles_to_bull_not_neutral(tmp_path: Path) -> None:
    """Unanimous green benchmarks + non-fading intraday + falling VIXY must resolve BULL (+1)."""
    from datetime import timedelta

    from tier0_sota.discovery import compute_causal_market_regime

    # Exact 03:13 ET OVERNIGHT scenario (08:13Z) where 1m bars consolidate near highs after gap-up.
    now_utc = datetime(2026, 11, 30, 8, 13, 36, tzinfo=UTC)
    last_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)

    def _flat_grind_bars(start_px: float, end_px: float, *, n: int = 50) -> list[SimpleNamespace]:
        out: list[SimpleNamespace] = []
        for i in range(n):
            frac = i / max(1, n - 1)
            px = start_px + (end_px - start_px) * frac
            # Oscillate slightly on last 30m so raw 30-bar return stays below 20bp bull_thr.
            wiggle = 0.01 if i % 2 == 0 else -0.01
            ts = last_open - timedelta(minutes=(n - 1 - i))
            out.append(
                SimpleNamespace(
                    timestamp=ts,
                    open=px + wiggle,
                    high=px + 0.04,
                    low=px - 0.04,
                    close=px,
                    volume=50_000.0,
                )
            )
        return out

    # Add causal future bars AFTER now_utc to prove strict causal PIT invariance.
    future_ts = now_utc + timedelta(minutes=2)
    bars_map = {
        "SPY": _flat_grind_bars(600.00, 601.29)
        + [_make_ts_bar(future_ts, 580.0, 580.0, 500_000.0)],
        "QQQ": _flat_grind_bars(500.00, 501.97)
        + [_make_ts_bar(future_ts, 480.0, 480.0, 500_000.0)],
        "SOXX": _flat_grind_bars(220.00, 222.73)
        + [_make_ts_bar(future_ts, 200.0, 200.0, 500_000.0)],
        "RSP": _flat_grind_bars(180.00, 180.47),
        "SKUU": _flat_grind_bars(20.00, 23.20),
        "SNDK": _flat_grind_bars(42.00, 45.10),
    }
    prev_closes = {
        "SPY": 599.24,  # +0.342% daily GREEN, +0.215% intraday
        "QQQ": 497.84,  # +0.829% daily GREEN, +0.394% intraday
        "SOXX": 218.19,  # +2.082% daily GREEN, +1.239% intraday
        "RSP": 178.96,  # +0.846% daily GREEN, +0.260% intraday
        "VIXY": 35.00,  # -4.46% daily (risk-on)
        "SKUU": 20.00,
        "SNDK": 40.00,
    }

    class _OvernightGreenData:
        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return SimpleNamespace(data={s: bars_map[s] for s in syms if s in bars_map})

        def get_stock_snapshot(self, req: Any) -> dict[str, SimpleNamespace]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            out: dict[str, SimpleNamespace] = {}
            for s in syms:
                if s not in prev_closes:
                    continue
                px = 33.44 if s == "VIXY" else float(bars_map[s][49].close)
                out[s] = SimpleNamespace(
                    latest_trade=SimpleNamespace(price=px),
                    daily_bar=SimpleNamespace(
                        timestamp=now_utc, open=px, close=px, volume=400_000.0, vwap=px
                    ),
                    previous_daily_bar=SimpleNamespace(
                        timestamp="2026-11-27", close=prev_closes[s], volume=200_000.0
                    ),
                )
            return out

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    doc = ExtremeMoverScanner(
        screener_client=None,
        data_client=_OvernightGreenData(),
        trading_client=_FakeTradingClient(shortable=True, etb=True),
        pin_symbols=("SKUU", "SNDK"),
        universe_cache_path=tmp_path / "nms_cache.json",
    ).scan(top_k=10, now_utc=now_utc)
    mr = doc["macro_regime"]
    assert mr["regime"] == 1
    assert mr["regime_label"] == "BULL"
    assert mr["regime_substate"] == "RISK_ON_EXPANSION"
    assert mr["vix_proxy_daily_pct"] == pytest.approx(-4.457, abs=0.05)
    assert mr["spy_daily_pct"] > 0.3 and mr["qqq_daily_pct"] > 0.8 and mr["soxx_daily_pct"] > 2.0

    bundle = build_live_lane_preset_bundle(doc)
    b_by_sym = {r["symbol"]: r for r in bundle["top_potential_symbols"]}
    assert b_by_sym["SKUU"]["entry_hold_reason"] != "MACRO_REGIME_NEUTRAL"
    assert b_by_sym["SNDK"]["entry_hold_reason"] != "MACRO_REGIME_NEUTRAL"

    # Also verify compute_causal_market_regime honors majority bull [1, 1, 0] -> +1 without bear.
    t0 = datetime(2026, 10, 15, 13, 30, tzinfo=UTC)
    df_maj = pl.concat(
        [
            pl.DataFrame(
                {
                    "symbol": ["SPY"] * 50,
                    "t_ns": [int((t0 + timedelta(minutes=i)).timestamp() * 1e9) for i in range(50)],
                    "h": [500.0 + i * 0.25 + 0.1 for i in range(50)],
                    "l": [500.0 + i * 0.25 - 0.1 for i in range(50)],
                    "c": [500.0 + i * 0.25 for i in range(50)],
                    "v": [100_000.0] * 50,
                }
            ),
            pl.DataFrame(
                {
                    "symbol": ["QQQ"] * 50,
                    "t_ns": [int((t0 + timedelta(minutes=i)).timestamp() * 1e9) for i in range(50)],
                    "h": [420.0 + i * 0.25 + 0.1 for i in range(50)],
                    "l": [420.0 + i * 0.25 - 0.1 for i in range(50)],
                    "c": [420.0 + i * 0.25 for i in range(50)],
                    "v": [100_000.0] * 50,
                }
            ),
            pl.DataFrame(
                {
                    "symbol": ["SOXX"] * 50,
                    "t_ns": [int((t0 + timedelta(minutes=i)).timestamp() * 1e9) for i in range(50)],
                    "h": [220.1] * 50,
                    "l": [219.9] * 50,
                    "c": [220.0] * 50,
                    "v": [50_000.0] * 50,
                }
            ),
        ]
    )
    reg_maj = compute_causal_market_regime(df_maj)
    assert list(reg_maj.values())[-1] == 1


def test_scanner_early_long_short_avwap_oversold_and_parabolic_reversals_with_triggers(
    tmp_path: Path,
) -> None:
    """Whole-market scan ranks early LONG/SHORT, AVWAP pullback, oversold & parabolic reversals."""
    from datetime import timedelta

    now_utc = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)  # 10:30 ET RTH
    start_ts = now_utc - timedelta(minutes=20)

    def _bench(base: float, step: float) -> list[SimpleNamespace]:
        return [
            _make_ts_bar(
                start_ts + timedelta(minutes=i), base + i * step, base + (i + 1) * step, 80_000.0
            )
            for i in range(20)
        ]

    # 1. OVERBOUGHT PARABOLIC SHORT REVERSAL ("PEAK"):
    #    surges +8%, >=2*NATR > VWAP, red break < prior_low.
    peak_bars = [
        _make_ts_bar(start_ts + timedelta(minutes=i), 50.0, 50.10, 40_000.0) for i in range(18)
    ] + [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=18),
            open=52.00,
            high=54.60,
            low=53.90,
            close=54.40,
            volume=350_000.0,
        ),
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=19),
            open=54.20,
            high=54.25,
            low=53.50,
            close=53.65,
            volume=420_000.0,
        ),
    ]

    # 2. OVERSOLD CLIMAX LONG REVERSAL ("OVSD"):
    #    drops -8%, >=2*NATR < VWAP, green reclaim > prior_high.
    ovsd_bars = [
        _make_ts_bar(start_ts + timedelta(minutes=i), 80.0, 79.90, 40_000.0) for i in range(18)
    ] + [
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=18),
            open=75.00,
            high=73.40,
            low=72.60,
            close=72.80,
            volume=380_000.0,
        ),
        SimpleNamespace(
            timestamp=start_ts + timedelta(minutes=19),
            open=72.90,
            high=74.10,
            low=72.85,
            close=73.95,
            volume=410_000.0,
        ),
    ]

    # 3. AVWAP RECLAIM PULLBACK ("AVWP"): rallies, dips to touch AVWAP, reclaims above AVWAP/VWAP.
    avwp_bars: list[SimpleNamespace] = []
    for i in range(15):
        px = 100.0 + i * 0.25
        avwp_bars.append(
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=i),
                open=px - 0.1,
                high=px + 0.15,
                low=px - 0.15,
                close=px,
                volume=120_000.0,
            )
        )
    # 3-bar pullback touching ~102.0 AVWAP then causal reclaim back to 103.8.
    for j, (op, hi, lo, cl) in enumerate(
        [
            (103.4, 103.5, 102.5, 102.6),
            (102.6, 102.7, 101.8, 102.0),
            (102.0, 102.4, 101.7, 102.2),
            (102.2, 103.2, 102.1, 103.1),
            (103.1, 103.9, 103.0, 103.8),
        ]
    ):
        avwp_bars.append(
            SimpleNamespace(
                timestamp=start_ts + timedelta(minutes=15 + j),
                open=op,
                high=hi,
                low=lo,
                close=cl,
                volume=220_000.0 if j >= 3 else 90_000.0,
            )
        )

    # 4. High-liquidity large cap early mover ("MULA", +2.2%, $30M dollar vol).
    mula_bars = _bench(120.0, 0.13)

    bars_data = {
        "SPY": _bench(500.0, 0.15),
        "QQQ": _bench(420.0, 0.15),
        "SOXX": _bench(220.0, 0.12),
        "PEAK": peak_bars,
        "OVSD": ovsd_bars,
        "AVWP": avwp_bars,
        "MULA": mula_bars,
    }
    prev_closes = {
        "SPY": 499.0,
        "QQQ": 419.0,
        "SOXX": 219.0,
        "PEAK": 50.0,
        "OVSD": 80.0,
        "AVWP": 100.5,
        "MULA": 120.0,
    }
    snaps_map = {
        sym: SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=float(b_list[-1].close)),
            latest_quote=SimpleNamespace(
                timestamp=now_utc,
                bid_price=float(b_list[-1].close) * 0.9995,
                ask_price=float(b_list[-1].close) * 1.0005,
            ),
            daily_bar=SimpleNamespace(
                timestamp=now_utc,
                open=float(b_list[0].open),
                close=float(b_list[-1].close),
                volume=sum(float(x.volume) for x in b_list),
                vwap=float(b_list[-1].close) * 0.995,
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp="2026-10-14", close=prev_closes[sym], volume=1_500_000.0
            ),
        )
        for sym, b_list in bars_data.items()
    }

    class _MixTrading(_FakeTradingClient):
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ")
                for s in ("PEAK", "OVSD", "AVWP", "MULA")
            ]

    class _MixData:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return {s: snaps_map[s] for s in syms if s in snaps_map}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            tf = str(getattr(req, "timeframe", ""))
            if "Day" in tf or "1Day" in tf:
                return SimpleNamespace(data={})
            return SimpleNamespace(data={s: bars_data[s] for s in syms if s in bars_data})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    doc = ExtremeMoverScanner(
        screener_client=None,
        data_client=_MixData(),
        trading_client=_MixTrading(shortable=True, etb=True),
        pin_symbols=("PEAK", "OVSD", "AVWP", "MULA"),
        universe_cache_path=tmp_path / "nms_mix.json",
    ).scan(top_k=10, now_utc=now_utc)

    by_sym = {e["symbol"]: e for e in doc["entries"]}
    assert by_sym["PEAK"]["peak_confirmed"] is True
    assert by_sym["PEAK"]["side"] == "SELL"
    assert by_sym["PEAK"]["potential_category"] == "PARABOLIC_PEAK_REVERSAL"
    assert by_sym["PEAK"]["setup_archetype"] == "PEAK_REVERSAL"
    assert by_sym["PEAK"]["reversal_trigger_price"] == pytest.approx(53.90, abs=0.05)

    assert by_sym["OVSD"]["oversold_climax_confirmed"] is True
    assert by_sym["OVSD"]["side"] == "BUY"
    assert by_sym["OVSD"]["potential_category"] == "OVERSOLD_CLIMAX_REVERSAL"
    assert by_sym["OVSD"]["setup_archetype"] == "EXHAUSTION_HAMMER"
    assert by_sym["OVSD"]["reversal_trigger_price"] == pytest.approx(73.40, abs=0.05)

    assert by_sym["AVWP"]["avwap_reclaim"] is True
    assert by_sym["AVWP"]["setup_signal"] == "AVWAP_RECLAIM_PULLBACK"
    assert by_sym["AVWP"]["avwap_price"] is not None
    assert by_sym["AVWP"]["entry_trigger_price"] is not None
    assert by_sym["AVWP"]["avwap_trigger_price"] is not None
    assert 0.0 < by_sym["AVWP"]["min_trailing_pct"] <= 0.02

    early_syms = {r["symbol"]: r for r in doc["early_stage_ignition_movers"]}
    assert "MULA" in early_syms
    assert early_syms["MULA"]["liquidity_tier"] == "LARGE_CAP_LIQUID"


def test_exit_context_synthetic_uuid_fast_path_with_50_historical_decisions(
    tmp_path: Path,
) -> None:
    """Synthetic exit-<uuid> and exit-<uuid>-2 resolve in 1 get_order_by_id call."""
    from datetime import timedelta

    from tier0_sota.live.paper_farm import _ensure_entry_decisions_table

    parent_uuid = "3b9884c8-bc1b-454b-96b1-6801b357dd62"
    submitted = datetime(2026, 11, 25, 15, 30, tzinfo=UTC)
    target_cid = "soxs-parent-50"
    lane = AlpacaPaperLane("ALPACA_PA3", tmp_path, _FakeTradingClient(), CrossLaneSymbolLock())
    lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(lane.duckdb_path)) as db:
        _ensure_entry_decisions_table(db)
        for idx in range(50):
            cid = target_cid if idx == 49 else f"soxs-hist-{idx}"
            db.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
                "annual_rate, initial_stop, active_stop, natr_pct, decided_at) "
                "VALUES (?, 'SOXS', 'LONG', 25.00, 25.00, 'RTH', 'INVERSE_HEDGE_SOXS', "
                "0.0095, 24.50, 24.80, 0.02, ?)",
                [cid, submitted - timedelta(minutes=50 - idx)],
            )
        decisions = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT client_order_id,symbol,side,decision_price,arrival_price,session,"
                "origin,annual_rate,prior_close,decided_at FROM paper_entry_decisions"
            ).fetchall()
        }

    parent_order = SimpleNamespace(
        id=parent_uuid,
        client_order_id=target_cid,
        symbol="SOXS",
        side=SimpleNamespace(value="buy"),
        legs=[],
    )

    class _Quotes:
        def get_stock_quotes(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "SOXS": [
                        SimpleNamespace(
                            bid_price=24.78,
                            ask_price=24.82,
                            timestamp=submitted - timedelta(seconds=1),
                        )
                    ]
                }
            )

    for suffix in ("", "-2"):
        by_id_calls: list[str] = []
        by_cid_calls: list[str] = []

        class _FastBroker(_FakeTradingClient):
            def get_order_by_id(
                self, order_id: str, *_args: Any, _calls: list[str] = by_id_calls
            ) -> Any:
                _calls.append(order_id)
                assert order_id == parent_uuid
                return parent_order

            def get_order_by_client_id(self, cid: str, _calls: list[str] = by_cid_calls) -> Any:
                _calls.append(cid)
                raise AssertionError("O(1) fast path must make 0 get_order_by_client_id calls")

        lane.trading_client = _FastBroker()
        exit_order = SimpleNamespace(
            id=f"exit-oid{suffix}",
            replaces=None,
            symbol="SOXS",
            side=SimpleNamespace(value="sell"),
            stop_price=None,
            client_order_id=f"exit-{parent_uuid}{suffix}",
            submitted_at=submitted,
        )
        ctx = exit_context(lane, exit_order, decisions, _Quotes())
        assert len(by_id_calls) == 1
        assert by_cid_calls == []
        assert ctx is not None
        assert ctx[:4] == ("SOXS", "SHORT", Decimal("24.80"), Decimal("24.80"))
        assert ctx[5] == "PROTECTIVE_EXIT"
        assert ctx[8] == submitted


def test_reconcile_fills_caches_partial_exit_slices_and_advances_cursor(tmp_path: Path) -> None:
    """3 partial fill slices for one synthetic exit call get_order_by_id only twice total."""
    from datetime import timedelta

    from tier0_sota.live.paper_farm import _ensure_entry_decisions_table

    parent_uuid = "1afe4d65-d2c4-4630-8acc-fb4718b5b1c2"
    submitted = datetime(2026, 11, 25, 15, 30, tzinfo=UTC)
    parent_cid = "soxs-entry-parent"
    exit_oid = "exit-ord-slices"

    lane = AlpacaPaperLane("ALPACA_PA3", tmp_path, _FakeTradingClient(), CrossLaneSymbolLock())
    lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(lane.duckdb_path)) as db:
        _ensure_entry_decisions_table(db)
        for idx in range(48):
            db.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
                "annual_rate, initial_stop, active_stop, natr_pct, decided_at) "
                "VALUES (?, 'SOXS', 'LONG', 25.00, 25.00, 'RTH', 'INVERSE_HEDGE_SOXS', "
                "0.0095, 24.50, 24.80, 0.02, ?)",
                [f"soxs-old-{idx}", submitted - timedelta(hours=49 - idx)],
            )
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "annual_rate, initial_stop, active_stop, natr_pct, decided_at) "
            "VALUES (?, 'SOXS', 'LONG', 25.00, 25.00, 'RTH', 'INVERSE_HEDGE_SOXS', "
            "0.0095, 24.50, 24.80, 0.02, ?)",
            [parent_cid, submitted - timedelta(minutes=5)],
        )

    parent_order = SimpleNamespace(
        id=parent_uuid,
        client_order_id=parent_cid,
        symbol="SOXS",
        side=SimpleNamespace(value="buy"),
        legs=[],
    )
    exit_order = SimpleNamespace(
        id=exit_oid,
        replaces=None,
        symbol="SOXS",
        side=SimpleNamespace(value="sell"),
        stop_price=None,
        client_order_id=f"exit-{parent_uuid}",
        submitted_at=submitted,
    )
    activities = [
        {
            "id": f"act-{idx}",
            "order_id": exit_oid,
            "symbol": "SOXS",
            "side": "sell",
            "qty": "10",
            "cum_qty": str(idx * 10),
            "price": "24.79",
            "transaction_time": (submitted + timedelta(seconds=idx)).isoformat(),
        }
        for idx in (1, 2, 3)
    ]

    by_id_calls: list[str] = []
    by_cid_calls: list[str] = []

    class _SliceBroker(_FakeTradingClient):
        def get(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            assert path == "/account/activities/FILL"
            return activities if not (params or {}).get("page_token") else []

        def get_order_by_id(self, order_id: str, *_args: Any) -> Any:
            by_id_calls.append(order_id)
            if order_id == exit_oid:
                return exit_order
            if order_id == parent_uuid:
                return parent_order
            raise AssertionError(f"Unexpected order id lookup: {order_id}")

        def get_order_by_client_id(self, cid: str) -> Any:
            by_cid_calls.append(cid)
            raise AssertionError("Should not scan by client_order_id for synthetic exit-<uuid>")

    class _Quotes:
        def get_stock_quotes(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                data={
                    "SOXS": [
                        SimpleNamespace(
                            bid_price=24.78,
                            ask_price=24.82,
                            timestamp=submitted - timedelta(seconds=1),
                        )
                    ]
                }
            )

    lane.trading_client = _SliceBroker()
    recorded = reconcile_fills(lane, _Quotes())
    assert recorded == 3
    assert by_id_calls == [exit_oid, parent_uuid]
    assert by_cid_calls == []
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        tca_row = db.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
        cursor_tok = db.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account=?", [lane.account]
        ).fetchone()
    assert tca_row == (3,)
    assert cursor_tok == ("act-3",)


def test_exit_context_fallback_reverse_chronological_cache_and_fail_closed(
    tmp_path: Path,
) -> None:
    """Fallback checks newest decided_at first, reuses parent_cache, and stays fail-closed."""
    from datetime import timedelta

    t_old = datetime(2026, 11, 25, 14, 0, tzinfo=UTC)
    t_new = datetime(2026, 11, 25, 15, 0, tzinfo=UTC)
    fill_ts = t_new + timedelta(minutes=10)
    child = SimpleNamespace(
        id="oto-leg-new",
        replaces=None,
        symbol="NVDA",
        stop_price="101.00",
        client_order_id="oto-stop-leg",
        submitted_at=t_new,
        filled_at=fill_ts,
        side=SimpleNamespace(value="sell"),
    )
    parent_new = SimpleNamespace(
        id="par-new",
        client_order_id="cid-new",
        side=SimpleNamespace(value="buy"),
        legs=[child],
    )
    decisions = {
        "cid-old": ("NVDA", "LONG", 100, 100, "RTH", "AUTO", 0, None, t_old),
        "cid-404": (
            "NVDA",
            "LONG",
            100,
            100,
            "RTH",
            "AUTO",
            0,
            None,
            t_new - timedelta(minutes=5),
        ),
        "cid-new": ("NVDA", "LONG", 100, 100, "RTH", "AUTO", 0, None, t_new),
    }

    cid_lookups: list[str] = []
    id_lookups: list[str] = []

    class _FallbackBroker(_FakeTradingClient):
        def get_order_by_client_id(self, cid: str) -> Any:
            cid_lookups.append(cid)
            if cid == "cid-404":
                raise APIError(
                    "missing",
                    http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
                )
            if cid == "cid-new":
                return parent_new
            raise AssertionError(f"Older parent {cid} should not be queried after newest matched")

        def get_order_by_id(self, order_id: str, *_args: Any) -> Any:
            id_lookups.append(order_id)
            if order_id == "cyc-1":
                return SimpleNamespace(id="cyc-1", replaces="cyc-2")
            if order_id == "cyc-2":
                return SimpleNamespace(id="cyc-2", replaces="cyc-1")
            return parent_new

    class _Quotes:
        def __init__(self, *, empty: bool = False) -> None:
            self.empty = empty

        def get_stock_quotes(self, _req: Any) -> SimpleNamespace:
            if self.empty:
                return SimpleNamespace(data={"NVDA": []})
            return SimpleNamespace(
                data={
                    "NVDA": [
                        SimpleNamespace(
                            bid_price=100.98,
                            ask_price=101.02,
                            timestamp=fill_ts - timedelta(seconds=1),
                        )
                    ]
                }
            )

    lane = AlpacaPaperLane("ALPACA_PA2", tmp_path, _FallbackBroker(), CrossLaneSymbolLock())
    parent_cache: dict[str, Any] = {}
    ctx1 = exit_context(lane, child, decisions, _Quotes(), parent_cache=parent_cache)
    assert ctx1 is not None and ctx1[2] == Decimal("101.00")
    assert cid_lookups == ["cid-new"]
    assert id_lookups == ["par-new"]

    # Second call reuses parent_cache["cid-new"] with 0 extra broker lookups.
    ctx2 = exit_context(lane, child, decisions, _Quotes(), parent_cache=parent_cache)
    assert ctx2 == ctx1
    assert cid_lookups == ["cid-new"] and id_lookups == ["par-new"]

    # 404 entry in decisions is skipped cleanly and cached as None.
    only_404 = {"cid-404": decisions["cid-404"]}
    assert exit_context(lane, child, only_404, _Quotes(), parent_cache=parent_cache) is None
    assert parent_cache["cid-404"] is None

    # Cyclic replacement raises loudly.
    cyclic_child = SimpleNamespace(id="cyc-0", replaces="cyc-1", symbol="NVDA", client_order_id="x")
    with pytest.raises(ValueError, match="Cyclic paper order replacement chain"):
        exit_context(lane, cyclic_child, decisions, _Quotes())

    # Missing causal quote raises loudly.
    with pytest.raises(ValueError, match="Owned exit awaits a causal quote"):
        exit_context(lane, child, decisions, _Quotes(empty=True), parent_cache=parent_cache)


def test_wave9_causal_neutral_admission_and_refusals(tmp_path: Path) -> None:
    """NEUTRAL (0) admits verified causal setups while refusing unconfirmed movers."""
    etb = {"shortable": True, "easy_to_borrow": True, "borrow_source": "alpaca_paper_asset"}
    # Causal confirmations in NEUTRAL regime:
    assert is_causal_neutral_admission({"reversal_confirmed": True}) is True
    assert is_causal_neutral_admission({"avwap_reclaim": True}) is True
    assert is_causal_neutral_admission({"oversold_climax_confirmed": True}) is True
    assert is_causal_neutral_admission({"peak_confirmed": True}) is True
    assert (
        is_causal_neutral_admission(
            {"extreme_mover_eligible": True, "early_ignition_detected": True, "change_pct": -5.0}
        )
        is True
    )
    # Fail-closed below 5% or without causal confirmation:
    assert (
        is_causal_neutral_admission(
            {"extreme_mover_eligible": True, "early_ignition_detected": True, "change_pct": 4.99}
        )
        is False
    )
    assert (
        is_causal_neutral_admission(
            {"extreme_mover_eligible": False, "early_ignition_detected": True, "change_pct": 8.0}
        )
        is False
    )
    assert is_causal_neutral_admission({"extreme_mover_eligible": True, "change_pct": 9.0}) is False

    assert select_short_or_inverse_fallback(
        "NVDA",
        market_regime=0,
        borrow_meta={"side": "BUY", "reversal_confirmed": True},
        session="RTH",
    ) == ("NVDA", "LONG", "DIRECT_LONG_REVERSAL")
    assert select_short_or_inverse_fallback(
        "NVDA",
        market_regime=0,
        borrow_meta={"side": "SELL", "reversal_confirmed": True, **etb},
        session="RTH",
    ) == ("NVDA", "SHORT", "DIRECT_SHORT_ETB")
    assert select_short_or_inverse_fallback(
        "NVDA",
        market_regime=0,
        borrow_meta={"side": "SELL", "reversal_confirmed": True, **etb},
        session="OVERNIGHT",
    ) == ("NVDS", "LONG", "INVERSE_HEDGE_NVDS")
    assert select_short_or_inverse_fallback(
        "AAPL",
        market_regime=0,
        borrow_meta={"side": "BUY", "avwap_reclaim": True},
        session="RTH",
    ) == ("AAPL", "LONG", "TREND_ALIGNED_LONG")
    assert select_short_or_inverse_fallback(
        "AMD",
        market_regime=0,
        borrow_meta={"side": "BUY", "oversold_climax_confirmed": True},
        session="PRE_MARKET",
    ) == ("AMD", "LONG", "DIRECT_LONG_REVERSAL")
    assert select_short_or_inverse_fallback(
        "TSLA",
        market_regime=0,
        borrow_meta={
            "side": "BUY",
            "extreme_mover_eligible": True,
            "early_ignition_detected": True,
            "change_pct": 5.25,
        },
        session="RTH",
    ) == ("TSLA", "LONG", "TREND_ALIGNED_LONG")
    assert (
        select_short_or_inverse_fallback(
            "TSLA",
            market_regime=0,
            borrow_meta={
                "side": "BUY",
                "extreme_mover_eligible": True,
                "early_ignition_detected": True,
                "change_pct": 4.99,
            },
            session="RTH",
        )
        is None
    )

    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path / "neutral", alpaca_clients=clients)
    rows = {
        "AAPL": {
            "symbol": "AAPL",
            "side": "BUY",
            "last_price": 190.0,
            "natr_pct": "0.015",
            **MOVER_ADMISSION_EVIDENCE,
            "extreme_mover_eligible": True,
            "avwap_reclaim": True,
        },
        "MSFT": {
            "symbol": "MSFT",
            "side": "BUY",
            "last_price": 410.0,
            "natr_pct": "0.015",
            "extreme_mover_eligible": True,
            "early_ignition_detected": False,
            "change_pct": 6.5,
        },
    }
    admitted_plan = coord.route_situations(rows["AAPL"], rows, macro_regime=0, session="RTH")
    assert (
        isinstance(admitted_plan, pf.PaperLaneEntryPlan)
        and admitted_plan.symbol == "AAPL"
        and admitted_plan.side == "LONG"
    )
    refused_plan = coord.route_situations(rows["MSFT"], rows, macro_regime=0, session="RTH")
    assert refused_plan is None


def test_wave9_paper_handbook_variants_and_per_lane_cooldowns(tmp_path: Path) -> None:
    """PA1/PA2/PA3 carry distinct variants, cooldowns (30/45/25s), and RTH stop cadences."""
    from datetime import timedelta

    expected = {
        "ALPACA_PA1": ("AGGRESSIVE_ORB_BURST_AUTO_LEVERAGE", 30.0, 0.50),
        "ALPACA_PA2": ("STRUCTURAL_AVWAP_CATALYST_RUNNER", 45.0, 0.75),
        "ALPACA_PA3": ("TIGHT_LOSSLESS_CLIMAX_REVERSE_HEDGE", 25.0, 0.40),
    }
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path / "variants", alpaca_clients=clients)
    now = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)

    for acct, (variant, cd_secs, trail_secs) in expected.items():
        prof = ALPACA_LANE_PROFILES[acct]
        assert prof["handbook_variant"] == variant
        assert prof["reentry_cooldown_secs"] == cd_secs
        assert prof["trailing_modify_cadence_secs"] == trail_secs

        lane = coord.lanes[acct]
        spec = lane.order_handle_spec(session="RTH")
        assert spec["handbook_variant"] == variant
        assert spec["reentry_cooldown_secs"] == cd_secs
        assert spec["trailing_modify_cadence_secs"] == trail_secs
        assert execution._lane_reentry_cooldown_secs(lane) == cd_secs
        assert execution._lane_trailing_modify_cadence_secs(lane) == trail_secs

        guard = Guard(
            lane=lane,
            client_id=f"cid-{acct}",
            symbol="NVDA",
            side="LONG",
            initial=Decimal("98.00"),
            stop=Decimal("98.00"),
            natr=Decimal("0.015"),
            entered_session="RTH",
            triggered=False,
            parent=SimpleNamespace(
                id=f"par-{acct}", status=SimpleNamespace(value="filled"), filled_qty="10"
            ),
            child=SimpleNamespace(
                id=f"chi-{acct}", status=SimpleNamespace(value="filled"), stop_price="98.00"
            ),
        )
        cooldowns: dict[str, execution.RapidReentryCooldown] = {}
        execution.reconcile_closed_guards_for_reverse_and_reentry(
            coord,
            prev_guards={"NVDA": guard},
            active_guards={},
            positions={a: {} for a in ALPACA_LANE_PROFILES},
            pending_reverses={},
            reentry_cooldowns=cooldowns,
            session="RTH",
            now_utc=now,
        )
        cd = cooldowns["NVDA"]
        assert cd.is_ready(now + timedelta(seconds=cd_secs - 1)) is False
        assert cd.is_ready(now + timedelta(seconds=cd_secs)) is True


def test_wave10_adverse_selection_watch_and_mtf_sync_consumption(tmp_path: Path) -> None:
    """Lagged TCA watch gate (<=5 bps + structural trigger) & MTF green-tape inverse guard."""
    perf_dir = tmp_path / "perf"
    perf_dir.mkdir(parents=True, exist_ok=True)
    (perf_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "persymbol_telemetry": {
                    "paper_tca": [
                        {
                            "symbol": "BADMK",
                            "fills_count": 12,
                            "markout_60s_bps": -10.5,
                            "mean_is_bps": 2.0,
                        },
                        {
                            "symbol": "HIGHIS",
                            "fills_count": 10,
                            "markout_60s_bps": 1.0,
                            "mean_is_bps": 14.2,
                        },
                        {
                            "symbol": "SMALLN",
                            "fills_count": 9,
                            "markout_60s_bps": -20.0,
                            "mean_is_bps": 20.0,
                        },
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    watch_map = load_adverse_selection_tca_map(perf_dir)
    assert watch_map["BADMK"]["adverse_selection_watch"] is True
    assert watch_map["HIGHIS"]["adverse_selection_watch"] is True
    assert watch_map["SMALLN"]["adverse_selection_watch"] is False

    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(perf_dir, alpaca_clients=clients)
    rows = {
        "BADMK": {
            "symbol": "BADMK",
            "side": "BUY",
            "last_price": 100.0,
            "natr_pct": "0.015",
            "extreme_mover_eligible": True,
        },
        "HIGHIS": {
            "symbol": "HIGHIS",
            **MOVER_ADMISSION_EVIDENCE,
            "side": "BUY",
            "last_price": 100.0,
            "natr_pct": "0.015",
            "extreme_mover_eligible": True,
            "avwap_reclaim": True,
        },
        "SMALLN": {
            "symbol": "SMALLN",
            **MOVER_ADMISSION_EVIDENCE,
            "side": "BUY",
            "last_price": 100.0,
            "natr_pct": "0.015",
            "extreme_mover_eligible": True,
        },
    }
    # BADMK lacks structural trigger -> blocked!
    assert (
        coord.route_situations(
            rows["BADMK"],
            rows,
            macro_regime=1,
            session="OVERNIGHT",
            adverse_watch_symbols=watch_map,
        )
        is None
    )
    # HIGHIS has avwap_reclaim -> admitted, capped strictly to <= 5 bps passive collar!
    hi_plan = coord.route_situations(
        rows["HIGHIS"],
        rows,
        macro_regime=1,
        session="OVERNIGHT",
        adverse_watch_symbols=watch_map,
    )
    assert isinstance(hi_plan, pf.PaperLaneEntryPlan) and hi_plan.limit_price == Decimal("100.05")
    # SMALLN (< 10 fills) stays normal overnight 50 bps collar!
    sm_plan = coord.route_situations(
        rows["SMALLN"],
        rows,
        macro_regime=1,
        session="OVERNIGHT",
        adverse_watch_symbols=watch_map,
    )
    assert isinstance(sm_plan, pf.PaperLaneEntryPlan) and sm_plan.limit_price == Decimal("100.50")

    # MTF sync: PULLBACK_LONG_DIP / INTRADAY_GAP_FADE_IN_GREEN_TAPE with SOXX >= +3.0%
    # blocks counter-trend INVERSE_HEDGE_SOXS/SQQQ unless peak_confirmed=True.
    mtf_green = {
        "mtf_sync_state": "PULLBACK_LONG_DIP",
        "benchmarks": {"SOXX": {"daily_change_pct": 3.4}},
    }
    ctx_green = resolve_mtf_sync_context(
        {"potential_category": "INTRADAY_GAP_FADE_IN_GREEN_TAPE"}, mtf_sync=mtf_green
    )
    assert ctx_green["green_tape_ge_3pct"] is True
    assert ctx_green["block_countertrend_inverse"] is True
    assert ctx_green["prioritize_longs"] is True

    assert (
        select_short_or_inverse_fallback(
            "SMCI",
            market_regime=-1,
            borrow_meta={"side": "SELL", "peak_confirmed": False},
            session="OVERNIGHT",
            mtf_sync=mtf_green,
        )
        is None
    )
    assert (
        select_short_or_inverse_fallback(
            "AAPL",
            market_regime=-1,
            borrow_meta={"side": "SELL", "peak_confirmed": False},
            session="OVERNIGHT",
            sector_hint="QQQ",
            mtf_sync=mtf_green,
        )
        is None
    )
    assert select_short_or_inverse_fallback(
        "SMCI",
        market_regime=-1,
        borrow_meta={"side": "SELL", "peak_confirmed": True},
        session="OVERNIGHT",
        mtf_sync=mtf_green,
    ) == ("SOXS", "LONG", "INVERSE_HEDGE_SOXS")
    assert (
        select_short_or_inverse_fallback(
            "SOXS",
            market_regime=-1,
            borrow_meta={"side": "BUY", "peak_confirmed": False},
            session="RTH",
            mtf_sync=mtf_green,
        )
        is None
    )
    assert select_short_or_inverse_fallback(
        "NVDA",
        market_regime=0,
        borrow_meta={"side": "BUY"},
        session="RTH",
        mtf_sync=mtf_green,
    ) == ("NVDA", "LONG", "TREND_ALIGNED_LONG")

    # BOUNCE_SHORT_FADE / STRONG_SHORT prioritizes aligned SHORTs cleanly.
    mtf_short = {"mtf_sync_state": "BOUNCE_SHORT_FADE"}
    ctx_short = resolve_mtf_sync_context(mtf_sync=mtf_short)
    assert ctx_short["prioritize_shorts"] is True
    etb = {"shortable": True, "easy_to_borrow": True, "borrow_source": "alpaca_paper_asset"}
    assert select_short_or_inverse_fallback(
        "NVDA",
        market_regime=0,
        borrow_meta={"side": "SELL", **etb},
        session="RTH",
        mtf_sync=mtf_short,
    ) == ("NVDA", "SHORT", "DIRECT_SHORT_ETB")

    # PR #151 real producer schema (`benchmark_daily_pct` flat + `per_benchmark` 1D return_pct)
    # works even when `market_rows={}`.
    pr151_sync = {
        "mtf_sync_state": "PULLBACK_LONG_DIP",
        "benchmark_daily_pct": {"SPY": 1.5, "QQQ": 3.25, "SOXX": 2.1},
        "per_benchmark": {"QQQ": {"1D": {"return_pct": 3.25}}},
    }
    pr151_ctx = resolve_mtf_sync_context(mtf_sync=pr151_sync, market_rows={})
    assert pr151_ctx["green_tape_ge_3pct"] is True
    assert pr151_ctx["block_countertrend_inverse"] is True
    assert (
        select_short_or_inverse_fallback(
            "AAPL",
            market_regime=-1,
            borrow_meta={"side": "SELL", "peak_confirmed": False},
            session="OVERNIGHT",
            sector_hint="QQQ",
            mtf_sync=pr151_sync,
        )
        is None
    )


def test_wave12_mtf_decisive_entry_liquidity_tiers_and_paper_cash_scaling(
    tmp_path: Path,
) -> None:
    """Wave 12 decisive scoring disarms false alarms and scales PA3/Paper cash by tier."""
    # 1. Liquidity quality classification.
    q_t1 = classify_symbol_liquidity_quality(
        {"last_price": 120.0, "dollar_vol": 250_000_000, "spread_bps": 4.0}
    )
    assert q_t1["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    q_t2 = classify_symbol_liquidity_quality(
        {"last_price": 18.0, "dollar_vol": 25_000_000, "spread_bps": 12.0}
    )
    assert q_t2["symbol_quality_tier"] == "TIER_2_MID_INSTITUTIONAL_LIQUID"
    q_t3 = classify_symbol_liquidity_quality(
        {
            "last_price": 120.0,
            "dollar_vol": 250_000_000,
            "spread_bps": 4.0,
            "adverse_selection_watch": True,
        }
    )
    assert q_t3["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    # 2. Weak 1/5 MTF + low volume mega-cap false alarm is disarmed (< 65).
    weak_row = {
        "symbol": "DRIFT",
        "side": "BUY",
        "last_price": 150.0,
        "natr_pct": "0.015",
        "dollar_vol": 150_000_000,
        "spread_bps": 4.0,
        "rvol_normalized": 1.0,
        "vol_buildup_ratio": 1.1,
        "mtf_summary": {"1m": "UP", "5m": "DOWN", "15m": "DOWN", "1h": "DOWN", "1D": "DOWN"},
        "extreme_mover_eligible": True,
    }
    weak_dec = evaluate_mtf_decisive_entry(weak_row)
    assert weak_dec["admitted"] is False
    assert weak_dec["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert weak_dec["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert "LOW_VOLUME_CONVICTION" in weak_dec["disarm_reasons"]

    # 3. High-conviction 5/5 MTF + UV + AVWAP reclaim hits DECISIVE_TIER_S (>= 85).
    strong_row = {
        "symbol": "NVDA",
        "side": "BUY",
        "last_price": 140.0,
        "natr_pct": "0.012",
        "dollar_vol": 500_000_000,
        "spread_bps": 3.0,
        "rvol_normalized": 3.2,
        "vol_buildup_ratio": 2.3,
        "hidden_volume_ratio": 2.4,
        "darkpool_trf_ratio": 0.44,
        "avwap_reclaim": True,
        "first_hint_uv_ignition": True,
        "prewall_edge_tier": "POSITIVE_PREWALL_EDGE",
        "mtf_summary": {
            "mtf_sync_state": "STRONG_LONG",
            "1m": "UP",
            "5m": "UP",
            "15m": "UP",
            "1h": "UP",
            "1D": "UP",
        },
        "extreme_mover_eligible": True,
    }
    strong_dec = evaluate_mtf_decisive_entry(strong_row)
    assert strong_dec["admitted"] is True
    assert strong_dec["confidence_tier"] == "DECISIVE_TIER_S"
    assert strong_dec["decisive_setup_mode"] == "MTF_CONFIDENT_MOVER_LONG"
    assert strong_dec["decisive_confidence_score"] >= Decimal("85")

    # 4. Reversal mode detection.
    rev_dec = evaluate_mtf_decisive_entry(
        strong_row
        | {
            "side": "SELL",
            "peak_confirmed": True,
            "mtf_summary": {"1m": -1, "5m": -1, "15m": -1, "1h": -1, "1D": -1},
        },
        side="SHORT",
    )
    assert rev_dec["admitted"] is True
    assert rev_dec["decisive_setup_mode"] == "MTF_DECISIVE_REVERSE_SHORT"

    # 5. Paper cash scaling boosts PA3 L3_AVWAP_TIGHT_LOCK up to 0.95 & clamps TIER_3 <= 0.10.
    pa3_scale = resolve_dynamic_confidence_sizing(
        strong_dec,
        environment="PAPER",
        lane_profile=ALPACA_LANE_PROFILES["ALPACA_PA3"],
        equity=Decimal("100000"),
    )
    assert pa3_scale["max_notional_pct"] == Decimal("0.95")
    assert pa3_scale["risk_per_trade_pct"] == Decimal("0.0100")

    t3_scale = resolve_dynamic_confidence_sizing(
        strong_dec | {"symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"},
        environment="PAPER",
        lane_profile=ALPACA_LANE_PROFILES["ALPACA_PA3"],
        equity=Decimal("100000"),
    )
    assert t3_scale["max_notional_pct"] <= Decimal("0.10")

    # 6. Real Wave 10/11 scanner.py entries[] schema (`per_interval_votes`,
    #    `intervals_aligned_long`, `historical_edge_tier`, `tod_rvol`) + PULLBACK_LONG_DIP:
    scanner_real_row = {
        "symbol": "NVDA",
        "side": "BUY",
        "last_price": 140.0,
        "natr_pct": "0.012",
        "dollar_vol": 450_000_000,
        "spread_bps": 4.0,
        "tod_rvol": 3.0,
        "vol_buildup_ratio": 2.1,
        "hidden_volume_ratio": 2.2,
        "darkpool_trf_ratio": 0.42,
        "avwap_reclaim": True,
        "historical_context": {"historical_edge_tier": "PROVEN_POSITIVE_EDGE"},
        "mtf_summary": {
            "mtf_sync_state": "PULLBACK_LONG_DIP",
            "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        },
        "extreme_mover_eligible": True,
    }
    green_sync = {
        "mtf_sync_state": "PULLBACK_LONG_DIP",
        "benchmark_daily_pct": {"SPY": 1.8, "QQQ": 3.4, "SOXX": 3.8},
    }
    nvda_green = evaluate_mtf_decisive_entry(scanner_real_row, mtf_sync=green_sync)
    assert nvda_green["admitted"] is True
    assert nvda_green["confidence_tier"] == "DECISIVE_TIER_S"
    assert nvda_green["decisive_confidence_score"] >= Decimal("85")

    # Counter-trend inverse (SOXS) and SHORT without peak_confirmed MUST be disarmed on +3% tape.
    soxs_blocked = evaluate_mtf_decisive_entry(
        scanner_real_row | {"symbol": "SOXS", "side": "BUY", "peak_confirmed": False},
        mtf_sync=green_sync,
    )
    assert soxs_blocked["admitted"] is False
    assert "MTF_GREEN_TAPE_COUNTERTREND" in soxs_blocked["disarm_reasons"]

    nvda_short_blocked = evaluate_mtf_decisive_entry(
        scanner_real_row | {"side": "SELL", "peak_confirmed": False},
        mtf_sync=green_sync,
        side="SHORT",
    )
    assert nvda_short_blocked["admitted"] is False
    assert "MTF_GREEN_TAPE_COUNTERTREND" in nvda_short_blocked["disarm_reasons"]

    # NEGATIVE_PREWALL_EDGE from historical_context demotes symbol quality strictly to TIER_3.
    neg_q = classify_symbol_liquidity_quality(
        scanner_real_row
        | {
            "historical_context": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
            "mtf_summary": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
        }
    )
    assert neg_q["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    # 7. PaperFarmCoordinator.route_situations disarms weak false alarm & scales PA3 strong plan.
    clients = {acct: _FakeTradingClient() for acct in ALPACA_LANE_PROFILES}
    coord = PaperFarmCoordinator(tmp_path / "w12_paper", alpaca_clients=clients)
    rows = {"DRIFT": weak_row, "NVDA": strong_row}
    assert coord.route_situations(weak_row, rows, macro_regime=1, session="RTH") is None
    nvda_plan = coord.route_situations(strong_row, rows, macro_regime=1, session="RTH")
    assert isinstance(nvda_plan, pf.PaperLaneEntryPlan)
    assert nvda_plan.confidence_tier == "DECISIVE_TIER_S"
    assert nvda_plan.symbol_quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert nvda_plan.recommended_cash_alloc_pct is not None
    assert nvda_plan.recommended_cash_alloc_pct >= Decimal("0.65")


def test_wave12e_guard_fast_sell_gain_protect_exit_ratchet_and_status_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner gain protection locks >=82% at climax, triggers FAST_SELL_GAIN_PROTECT & 5s CD."""
    import time as _time
    from datetime import timedelta, tzinfo

    from alpaca.trading.enums import OrderSide as _OrderSide

    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    now = datetime(2026, 10, 15, 14, 45, tzinfo=UTC)

    class _RunnerBroker(_FakeTradingClient):
        def __init__(self, *, active: bool = True) -> None:
            super().__init__(shortable=True, etb=True)
            self.active = active
            self.canceled_ids: list[str] = []
            self.replaced: list[tuple[str, float]] = []
            self.exits: list[Any] = []
            self.child = SimpleNamespace(
                id="child-mu-1",
                symbol="MU",
                type="stop",
                qty="10",
                side=_OrderSide.SELL,
                status=SimpleNamespace(value="new"),
                stop_price="98.50",
                filled_qty="0",
                replaced_by=None,
            )
            self.parent = SimpleNamespace(
                id="parent-mu-1",
                client_order_id="cid-mu-w12e",
                symbol="MU",
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="100.00",
                legs=[self.child],
                submitted_at=now,
            )
            self.confirmed["child-mu-1"] = self.child

        def get_all_positions(self) -> list[Any]:
            return (
                [
                    SimpleNamespace(
                        symbol="MU",
                        qty="10",
                        qty_available="10",
                        side="long",
                        avg_entry_price="100.00",
                        current_price="106.80",
                    )
                ]
                if self.active
                else []
            )

        def get_open_position(self, symbol: str) -> Any:
            if self.active and symbol == "MU":
                return self.get_all_positions()[0]
            raise APIError(
                json.dumps({"message": "position does not exist"}),
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

        def get_order_by_client_id(self, client_order_id: str) -> Any:
            for rec in self.confirmed.values():
                if getattr(rec, "client_order_id", None) == client_order_id:
                    return rec
            raise APIError(
                json.dumps({"message": "order not found"}),
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

        def get_orders(self, _req: Any = None) -> list[Any]:
            return [self.child] if self.child.status.value in {"new", "accepted"} else []

        def replace_order_by_id(self, order_id: str, req: object) -> Any:
            new_stop = str(getattr(req, "stop_price", ""))
            self.replaced.append((order_id, float(new_stop)))
            self.child.stop_price = new_stop
            return self.child

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            if order_id in self.confirmed:
                self.confirmed[order_id].status = SimpleNamespace(value="canceled")

        def submit_order(self, req: object) -> Any:
            self.exits.append(req)
            self.active = False
            rec = SimpleNamespace(
                id=f"exit-{len(self.exits)}",
                client_order_id=getattr(req, "client_order_id", "exit-1"),
                symbol="MU",
                side=_OrderSide.SELL,
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="106.45",
            )
            self.confirmed[rec.id] = rec
            return rec

        def get_order_by_id(self, order_id: str, *_args: Any, **_kwargs: Any) -> Any:
            return self.confirmed[order_id]

    pa1_broker = _RunnerBroker(active=True)
    clients = {
        "ALPACA_PA1": pa1_broker,
        "ALPACA_PA2": _RunnerBroker(active=False),
        "ALPACA_PA3": _RunnerBroker(active=False),
    }
    farm = PaperFarmCoordinator(tmp_path / "w12e_runner", alpaca_clients=clients)
    pa1 = farm.lanes["ALPACA_PA1"]

    guard = execution.Guard(
        lane=pa1,
        client_id="cid-mu-w12e",
        symbol="MU",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=pa1_broker.parent,
        child=pa1_broker.child,
        calibrated_min_trailing_pct=Decimal("0.0060"),
        _synthetic_parent=True,
    )
    monkeypatch.setattr(guard, "save", lambda: None)
    guard.checked = _time.monotonic()

    # Step 1: Runner reaches +6.80% (106.80): dynamic profit lock secures >=82% (105.58).
    guard.on_price(Decimal("106.80"), "RTH")
    assert guard.fast_sell_armed is True
    assert guard.stop >= Decimal("105.58")
    assert len(pa1_broker.replaced) >= 1
    assert execution._lane_remaining_total_rpm(pa1) >= 400
    assert (
        execution._lane_trailing_modify_cadence_secs(
            pa1,
            fast_sell_armed=True,
            remaining_rpm=execution._lane_remaining_total_rpm(pa1),
        )
        == 0.35
    )

    # Under RPM load (< 400 remaining RPM), adaptive ratchet steps back to 1.0s to protect exits.
    now_epoch = _time.time()
    for _ in range(605):
        pa1.rate_budget._timestamps.append(now_epoch)
    assert (
        execution._lane_trailing_modify_cadence_secs(
            pa1,
            fast_sell_armed=True,
            remaining_rpm=execution._lane_remaining_total_rpm(pa1),
        )
        == 1.0
    )

    # Step 2: Tightened peak giveback on +6.8% runner (25 bps from 106.80 -> 106.50 = 28 bps)
    # fires FAST_SELL_GAIN_PROTECT via the protected 100 RPM exit reserve!
    guard.last_exit_check = 0.0
    guard.on_price(Decimal("106.50"), "RTH")
    assert guard.triggered is True
    assert guard.trigger_cause == "FAST_SELL_GAIN_PROTECT"
    assert "child-mu-1" in pa1_broker.canceled_ids
    # Tick 2 submits the released exit order via the 100 RPM exit reserve.
    guard.last_exit_check = 0.0
    guard.checked = _time.monotonic()
    guard.on_price(Decimal("106.50"), "RTH")
    assert len(pa1_broker.exits) == 1
    assert pa1.counters["fast_sells"] >= 1
    assert pa1.counters["gain_protect_exits"] == 1

    # Step 3: Flat close records 5.0s fast_sell_exit cooldown on ALPACA_PA1.
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"MU": guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses={},
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    mu_cd = cooldowns["MU"]
    assert mu_cd.exit_in_profit is True
    assert mu_cd.fast_sell_exit is True
    assert mu_cd.is_ready(now + timedelta(seconds=4)) is False
    assert mu_cd.is_ready(now + timedelta(seconds=5)) is True

    # Step 4: Verify execution_worker status JSON exposes gain_protect_exits_total,
    #         fast_sell_reentries_total, and dynamic_ratchet_cadence_secs on clean 6s re-entry.
    import asyncio
    import threading

    from alpaca.data.enums import DataFeed

    from tier0_sota.live.paper_farm import open_bounded_duckdb

    class _ExecStatusBroker(_FakeTradingClient):
        def __init__(self, acct_name: str, **kw: Any) -> None:
            super().__init__(**kw)
            import uuid as _uuid

            self.acct_name = acct_name
            self.acct_uuid = _uuid.uuid5(_uuid.NAMESPACE_DNS, acct_name)

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.acct_uuid,
                status=SimpleNamespace(value="ACTIVE"),
                equity="100000",
                last_equity="100000",
                buying_power="200000",
                cash="100000",
                non_marginable_buying_power="100000",
                initial_margin="0",
                maintenance_margin="0",
                multiplier="2",
                shorting_enabled=True,
                trading_blocked=False,
                transfers_blocked=False,
                account_blocked=False,
                trade_suspended_by_user=False,
                pattern_day_trader=False,
            )

        def get_clock(self) -> SimpleNamespace:
            return SimpleNamespace(is_open=True)

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, _req: Any = None) -> list[Any]:
            return []

        def submit_order(self, req: object) -> Any:
            rec = SimpleNamespace(
                id=f"ord-{len(self.confirmed) + 1}",
                client_order_id=getattr(req, "client_order_id", "cid-re-mu"),
                symbol=getattr(req, "symbol", "MU"),
                side=getattr(req, "side", _OrderSide.BUY),
                status=SimpleNamespace(value="filled"),
                filled_qty=str(getattr(req, "qty", "5")),
                filled_avg_price="106.50",
                limit_price=str(getattr(req, "limit_price", "106.52")),
                stop_price=None,
                legs=[],
                submitted_at=tick_time,
            )
            self.confirmed[rec.id] = rec
            return rec

        def get_order_by_id(self, order_id: str, *_args: Any, **_kwargs: Any) -> Any:
            return self.confirmed[order_id]

        def get_order_by_client_id(self, client_order_id: str) -> Any:
            for rec in self.confirmed.values():
                if getattr(rec, "client_order_id", None) == client_order_id:
                    return rec
            raise APIError(
                json.dumps({"message": "order not found"}),
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                tradable=True,
                shortable=True,
                easy_to_borrow=True,
                attributes=[],
            )

    re_dir = tmp_path / "w12e_exec_status"
    re_dir.mkdir(parents=True, exist_ok=True)
    (re_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": True,
                "liquid_ge10_within_2x_envelope": True,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )
    re_clients = {
        acct: _ExecStatusBroker(acct, shortable=True, etb=True) for acct in ALPACA_LANE_PROFILES
    }
    re_farm = PaperFarmCoordinator(
        re_dir,
        alpaca_clients=re_clients,
        alpaca_rate_budget_max_rpm=1000,
    )
    re_pa1 = re_farm.lanes["ALPACA_PA1"]
    re_pa1.counters["gain_protect_exits"] = 1
    tick_time = datetime.now(UTC)

    class _ClockMeta(type):
        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, datetime)  # DuckDB returns ordinary datetime instances.

    class _TickClock(datetime, metaclass=_ClockMeta):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> _TickClock:
            return cls.fromtimestamp(tick_time.timestamp(), tz)

    monkeypatch.setattr(execution, "datetime", _TickClock)
    with open_bounded_duckdb(re_pa1.duckdb_path) as db_r:
        execution._ensure_entry_decisions_table(db_r)
        db_r.execute(
            "INSERT INTO paper_entry_decisions ("
            "client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "initial_stop, natr_pct, closed_at, active_stop, exit_triggered, decided_at, "
            "close_cause, entry_qty"
            ") VALUES ("
            "'cid-prev-mu', 'MU', 'LONG', 100.00, 100.00, 'RTH', 'SCANNER_MOMENTUM', "
            "98.50, 0.035, ?, 105.58, TRUE, ?, 'FAST_SELL_GAIN_PROTECT', 5)",
            [tick_time - timedelta(seconds=3), tick_time - timedelta(seconds=15)],
        )
    (re_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": tick_time.isoformat(),
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "MU",
                        "side": "BUY",
                        "session": "RTH",
                        "bar_close_utc": tick_time.isoformat(),
                        "last_price": 106.50,
                        "prior_close": 100.00,
                        "natr_pct": 0.035,
                        "dollar_vol": 450_000_000,
                        "spread_bps": 4.0,
                        "rvol_normalized": 4.0,
                        "tod_rvol": 4.0,
                        "vol_buildup_ratio": 2.2,
                        "hidden_volume_ratio": 2.0,
                        "darkpool_trf_ratio": 0.40,
                        "avwap_reclaim": True,
                        "historical_context": {"historical_edge_tier": "PROVEN_POSITIVE_EDGE"},
                        "mtf_summary": {
                            "mtf_sync_state": "TREND_ALIGNED_LONG",
                            "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
                            "intervals_aligned_long": 5,
                            "intervals_aligned_short": 0,
                            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                        },
                        "extreme_mover_eligible": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    stop_ev = threading.Event()
    sub_ev = threading.Event()

    class _W12EStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.cb: Any = None

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.cb = callback
            if "MU" in symbols and self.feed == DataFeed.SIP:
                sub_ev.set()

        def unsubscribe_trades(self, *_symbols: str) -> None:
            return None

        def run(self) -> None:
            nonlocal tick_time
            if self.feed == DataFeed.SIP:
                try:
                    assert sub_ev.wait(5), "MU was never subscribed on SIP"
                    # At 3s (< 5.0s PA1 fast-sell cooldown): blocked.
                    asyncio.run(
                        self.cb(SimpleNamespace(symbol="MU", price=106.50, timestamp=tick_time))
                    )
                    assert re_pa1.counters.get("reentry_cooldown_blocks", 0) == 1
                    # At 6s the same ledger close permits re-entry.
                    tick_time += timedelta(seconds=3)
                    asyncio.run(
                        self.cb(SimpleNamespace(symbol="MU", price=106.50, timestamp=tick_time))
                    )
                finally:
                    stop_ev.set()
            else:
                stop_ev.wait(5)

        def stop(self) -> None:
            stop_ev.set()

    class _QuoteDataClient:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "MU": SimpleNamespace(
                    bid_price=106.48,
                    ask_price=106.52,
                    timestamp=tick_time,
                )
            }

    data_r = _QuoteDataClient()
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _d: re_farm)
    monkeypatch.setattr(execution, "StockDataStream", _W12EStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=data_r),
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")
    execution.run_execution(re_dir, stop=stop_ev)

    status_doc = json.loads((re_dir / "paper_farm_execution_status.json").read_text("utf-8"))
    assert status_doc["gain_protect_exits_total"] == 1
    assert status_doc["reentry_cooldown_blocks_total"] == 1
    assert status_doc["fast_sell_reentries_total"] == 1
    assert status_doc["dynamic_ratchet_cadence_secs"]["ALPACA_PA1"] in (0.35, 0.5)
    assert (
        status_doc["rate_budget_live_rpm"]["per_account"]["ALPACA_PA1"][
            "dynamic_ratchet_cadence_secs"
        ]
        == status_doc["dynamic_ratchet_cadence_secs"]["ALPACA_PA1"]
    )


def test_wave12e_broker_owned_native_stop_fill_and_latest_close_cause_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RTH native-stop fill after profit lock, latest-close-cause filter, and behind-price guard."""
    import asyncio
    import threading
    import time as _time
    import uuid as _uuid
    from datetime import timedelta

    from alpaca.data.enums import DataFeed
    from alpaca.trading.enums import OrderSide as _OrderSide

    from tier0_sota.live.paper_farm import open_bounded_duckdb

    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    now = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)

    # 1. RTH broker-owned native child stop breach sets FAST_SELL_GAIN_PROTECT,
    #    persists close_cause on flat restore_guards, and counts exits once cleanly.
    class _NativeStopBroker(_FakeTradingClient):
        def __init__(self, *, active: bool = True) -> None:
            super().__init__(shortable=True, etb=True)
            self.active = active
            self.replaced: list[float] = []
            self.exits: list[Any] = []
            self.child = SimpleNamespace(
                id="child-native-1",
                client_order_id="stop-native-1",
                symbol="MU",
                type="stop",
                qty="10",
                side=_OrderSide.SELL,
                status=SimpleNamespace(value="new"),
                stop_price="98.50",
                filled_qty="0",
                replaced_by=None,
            )
            self.parent = SimpleNamespace(
                id="parent-native-1",
                client_order_id="cid-native-mu",
                symbol="MU",
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="100.00",
                legs=[self.child],
                submitted_at=now,
                filled_at=now - timedelta(seconds=30),
            )
            self.confirmed["parent-native-1"] = self.parent
            self.confirmed["child-native-1"] = self.child

        def get_all_positions(self) -> list[Any]:
            return (
                [
                    SimpleNamespace(
                        symbol="MU",
                        qty="10",
                        qty_available="10",
                        side="long",
                        avg_entry_price="100.00",
                        current_price="105.50",
                    )
                ]
                if self.active
                else []
            )

        def get_orders(self, _req: Any = None) -> list[Any]:
            return [self.child] if self.child.status.value in {"new", "accepted"} else []

        def replace_order_by_id(self, order_id: str, req: object) -> Any:
            new_stop = str(getattr(req, "stop_price", ""))
            self.replaced.append(float(new_stop))
            self.child.stop_price = new_stop
            return self.child

        def submit_order(self, req: object) -> Any:
            self.exits.append(req)
            raise AssertionError("Broker-owned native stop must not submit duplicate exit order")

        def get_order_by_id(self, order_id: str, *_args: Any, **_kwargs: Any) -> Any:
            return self.confirmed[order_id]

        def get_order_by_client_id(self, client_order_id: str) -> Any:
            for rec in self.confirmed.values():
                if getattr(rec, "client_order_id", None) == client_order_id:
                    return rec
            raise APIError(
                json.dumps({"message": "order not found"}),
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

    native_dir = tmp_path / "w12e_native_stop"
    native_dir.mkdir(parents=True, exist_ok=True)
    pa1_broker = _NativeStopBroker(active=True)
    farm_n = PaperFarmCoordinator(
        native_dir,
        alpaca_clients={
            "ALPACA_PA1": pa1_broker,
            "ALPACA_PA2": _NativeStopBroker(active=False),
            "ALPACA_PA3": _NativeStopBroker(active=False),
        },
        alpaca_rate_budget_max_rpm=1000,
    )
    pa1_n = farm_n.lanes["ALPACA_PA1"]
    with open_bounded_duckdb(pa1_n.duckdb_path) as db_n:
        execution._ensure_entry_decisions_table(db_n)
        db_n.execute(
            "INSERT INTO paper_entry_decisions ("
            "client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "initial_stop, natr_pct, active_stop, decided_at, entry_qty"
            ") VALUES ("
            "'cid-native-mu', 'MU', 'LONG', 100.00, 100.00, 'RTH', 'SCANNER_MOMENTUM', "
            "98.50, 0.015, 98.50, current_timestamp - INTERVAL '30 seconds', 10)"
        )
    native_guard = execution.Guard(
        lane=pa1_n,
        client_id="cid-native-mu",
        symbol="MU",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=pa1_broker.parent,
        child=pa1_broker.child,
        calibrated_min_trailing_pct=Decimal("0.0060"),
        _synthetic_parent=True,
    )
    monkeypatch.setattr(native_guard, "save", lambda: None)
    native_guard.checked = _time.monotonic()

    # Step 1a: Runner ratchets native child stop to >=105.58; print through 105.58 -> 105.50
    # hits broker_stop_covers_price=True and tags FAST_SELL_GAIN_PROTECT without duplicate exit.
    native_guard.on_price(Decimal("106.80"), "RTH")
    assert Decimal(pa1_broker.child.stop_price) >= Decimal("105.58")
    native_guard.on_price(Decimal("105.50"), "RTH")
    assert native_guard.trigger_cause == "FAST_SELL_GAIN_PROTECT"
    assert native_guard.triggered is False
    assert native_guard.gain_protect_counted is False
    assert pa1_broker.exits == []

    # Step 1b: Broker fills child stop; restore_guards persists FAST_SELL_GAIN_PROTECT,
    # and reconcile_closed_guards_for_reverse_and_reentry counts + sets 5.0s cooldown ONCE.
    pa1_broker.active = False
    pa1_broker.child.status = SimpleNamespace(value="filled")
    pa1_broker.child.filled_qty = "10"
    restored = execution.restore_guards(
        farm_n,
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        existing_guards={"MU": native_guard},
    )
    assert "MU" not in restored
    with open_bounded_duckdb(pa1_n.duckdb_path) as db_chk:
        row_chk = db_chk.execute(
            "SELECT close_cause FROM paper_entry_decisions WHERE client_order_id='cid-native-mu'"
        ).fetchone()
        assert row_chk is not None and row_chk[0] == "FAST_SELL_GAIN_PROTECT"

    cds_n: dict[str, execution.RapidReentryCooldown] = {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm_n,
        prev_guards={"MU": native_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses={},
        reentry_cooldowns=cds_n,
        session="RTH",
        now_utc=now,
    )
    # Call reconcile again to confirm idempotency (no double-counting!).
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm_n,
        prev_guards={"MU": native_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses={},
        reentry_cooldowns=cds_n,
        session="RTH",
        now_utc=now,
    )
    assert pa1_n.counters["gain_protect_exits"] == 1
    assert pa1_n.counters["fast_sells"] == 1
    assert cds_n["MU"].fast_sell_exit is True
    assert cds_n["MU"].is_ready(now + timedelta(seconds=4)) is False
    assert cds_n["MU"].is_ready(now + timedelta(seconds=5)) is True

    # 2. Regression: FAST_SELL_GAIN_PROTECT followed by a losing STOP_BREACH must NOT count as
    #    fast_sell_reentries on the next admitted entry.
    class _LatestCauseBroker(_FakeTradingClient):
        def __init__(self, acct_name: str, **kw: Any) -> None:
            super().__init__(**kw)
            self.acct_uuid = _uuid.uuid5(_uuid.NAMESPACE_DNS, acct_name)

        def get_account(self) -> SimpleNamespace:
            return SimpleNamespace(
                id=self.acct_uuid,
                status=SimpleNamespace(value="ACTIVE"),
                equity="100000",
                last_equity="100000",
                buying_power="200000",
                cash="100000",
                non_marginable_buying_power="100000",
                initial_margin="0",
                maintenance_margin="0",
                multiplier="2",
                shorting_enabled=True,
                trading_blocked=False,
                transfers_blocked=False,
                account_blocked=False,
                trade_suspended_by_user=False,
                pattern_day_trader=False,
            )

        def get_clock(self) -> SimpleNamespace:
            return SimpleNamespace(is_open=True)

        def get_all_positions(self) -> list[Any]:
            return []

        def get_orders(self, _req: Any = None) -> list[Any]:
            return []

        def submit_order(self, req: object) -> Any:
            rec = SimpleNamespace(
                id=f"ord-{len(self.confirmed) + 1}",
                client_order_id=getattr(req, "client_order_id", "cid-nvda-re"),
                symbol=getattr(req, "symbol", "NVDA"),
                side=getattr(req, "side", _OrderSide.BUY),
                status=SimpleNamespace(value="filled"),
                filled_qty=str(getattr(req, "qty", "5")),
                filled_avg_price="140.00",
                limit_price=str(getattr(req, "limit_price", "140.02")),
                stop_price=None,
                legs=[],
                submitted_at=datetime.now(UTC),
            )
            self.confirmed[rec.id] = rec
            return rec

        def get_order_by_id(self, order_id: str, *_args: Any, **_kwargs: Any) -> Any:
            return self.confirmed[order_id]

        def get_order_by_client_id(self, client_order_id: str) -> Any:
            for rec in self.confirmed.values():
                if getattr(rec, "client_order_id", None) == client_order_id:
                    return rec
            raise APIError(
                json.dumps({"message": "order not found"}),
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                tradable=True,
                shortable=True,
                easy_to_borrow=True,
                attributes=[],
            )

    lat_dir = tmp_path / "w12e_latest_cause"
    lat_dir.mkdir(parents=True, exist_ok=True)
    (lat_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": True,
                "liquid_ge10_within_2x_envelope": True,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )
    lat_farm = PaperFarmCoordinator(
        lat_dir,
        alpaca_clients={
            acct: _LatestCauseBroker(acct, shortable=True, etb=True)
            for acct in ALPACA_LANE_PROFILES
        },
        alpaca_rate_budget_max_rpm=1000,
    )
    lat_pa1 = lat_farm.lanes["ALPACA_PA1"]
    with open_bounded_duckdb(lat_pa1.duckdb_path) as db_l:
        execution._ensure_entry_decisions_table(db_l)
        db_l.execute(
            "INSERT INTO paper_entry_decisions ("
            "client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "initial_stop, natr_pct, closed_at, active_stop, exit_triggered, decided_at, "
            "close_cause, entry_qty"
            ") VALUES ("
            "'cid-nvda-old-gp', 'NVDA', 'LONG', 130.00, 130.00, 'RTH', 'SCANNER_MOMENTUM', "
            "128.00, 0.035, current_timestamp - INTERVAL '120 seconds', 136.00, TRUE, "
            "current_timestamp - INTERVAL '150 seconds', 'FAST_SELL_GAIN_PROTECT', 5)"
        )
        db_l.execute(
            "INSERT INTO paper_entry_decisions ("
            "client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
            "initial_stop, natr_pct, closed_at, active_stop, exit_triggered, decided_at, "
            "close_cause, entry_qty"
            ") VALUES ("
            "'cid-nvda-new-loss', 'NVDA', 'LONG', 140.00, 140.00, 'RTH', 'SCANNER_MOMENTUM', "
            "138.00, 0.035, current_timestamp - INTERVAL '70 seconds', 138.00, TRUE, "
            "current_timestamp - INTERVAL '90 seconds', 'STOP_BREACH', 5)"
        )
    now_l = datetime.now(UTC)
    (lat_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_l.isoformat(),
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "NVDA",
                        "side": "BUY",
                        "session": "RTH",
                        "bar_close_utc": now_l.isoformat(),
                        "last_price": 140.00,
                        "prior_close": 136.00,
                        "natr_pct": 0.035,
                        "dollar_vol": 450_000_000,
                        "spread_bps": 4.0,
                        "rvol_normalized": 4.0,
                        "tod_rvol": 4.0,
                        "vol_buildup_ratio": 2.2,
                        "hidden_volume_ratio": 2.0,
                        "darkpool_trf_ratio": 0.40,
                        "avwap_reclaim": True,
                        "historical_context": {"historical_edge_tier": "PROVEN_POSITIVE_EDGE"},
                        "mtf_summary": {
                            "mtf_sync_state": "TREND_ALIGNED_LONG",
                            "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
                            "intervals_aligned_long": 5,
                            "intervals_aligned_short": 0,
                            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                        },
                        "extreme_mover_eligible": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lat_stop = threading.Event()
    lat_sub = threading.Event()

    class _LatestCauseStream:
        def __init__(self, *_a: Any, feed: Any) -> None:
            self.feed = feed
            self.cb: Any = None

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.cb = callback
            if "NVDA" in symbols and self.feed == DataFeed.SIP:
                lat_sub.set()

        def unsubscribe_trades(self, *_symbols: str) -> None:
            return None

        def run(self) -> None:
            if self.feed == DataFeed.SIP:
                try:
                    assert lat_sub.wait(5), "NVDA was never subscribed on SIP"
                    asyncio.run(
                        self.cb(
                            SimpleNamespace(
                                symbol="NVDA", price=140.00, timestamp=datetime.now(UTC)
                            )
                        )
                    )
                finally:
                    lat_stop.set()
            else:
                lat_stop.wait(5)

        def stop(self) -> None:
            lat_stop.set()

    class _NvdaQuoteData:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=139.98,
                    ask_price=140.02,
                    timestamp=datetime.now(UTC),
                )
            }

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _d: lat_farm)
    monkeypatch.setattr(execution, "StockDataStream", _LatestCauseStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda *_a, **_kw: SimpleNamespace(data_client=_NvdaQuoteData()),
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _ns: "RTH")
    monkeypatch.setattr(execution, "PAPER_H130_MAX_SAME_SESSION_FIRES", 3)
    execution.run_execution(lat_dir, stop=lat_stop)

    assert lat_pa1.counters["rapid_reentries_admitted"] == 1
    assert lat_pa1.counters["fast_sell_reentries"] == 0

    # 3. Live safety: dyn_profit_stop is gated by behind(dyn_profit_stop, price) so it never
    #    sends ReplaceOrderRequest(stop_price >= price) on LONG (HTTP 422 prevention).
    beh_dir = tmp_path / "w12e_behind_guard"
    beh_dir.mkdir(parents=True, exist_ok=True)
    beh_broker = _NativeStopBroker(active=True)
    beh_child = SimpleNamespace(
        id="c-beh",
        status=SimpleNamespace(value="new"),
        stop_price="99.00",
        filled_qty="0",
        replaced_by=None,
    )
    beh_broker.child = beh_child
    beh_broker.confirmed["c-beh"] = beh_child
    farm_beh = PaperFarmCoordinator(
        beh_dir,
        alpaca_clients={
            "ALPACA_PA1": beh_broker,
            "ALPACA_PA2": _NativeStopBroker(active=False),
            "ALPACA_PA3": _NativeStopBroker(active=False),
        },
        alpaca_rate_budget_max_rpm=1000,
    )
    guard_behind = execution.Guard(
        lane=farm_beh.lanes["ALPACA_PA1"],
        client_id="cid-behind-guard",
        symbol="MU",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("99.00"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=SimpleNamespace(
            id="p-beh",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="100.00",
        ),
        child=beh_child,
        peak_favorable_px=Decimal("100.30"),
        fast_sell_armed=True,
        _synthetic_parent=True,
    )
    monkeypatch.setattr(guard_behind, "save", lambda: None)
    monkeypatch.setattr(
        guard_behind, "_effective_non_noise_min_trail_pct", lambda *_a, **_kw: Decimal("0.0050")
    )
    guard_behind.checked = _time.monotonic()
    # Pullback 0.22% < 0.50% (not breached), while dyn_profit_stop=100.10 >= price=100.08.
    # behind(dyn_profit_stop, price) must block ratcheting stop >= price!
    guard_behind.on_price(Decimal("100.08"), "RTH")
    assert guard_behind.triggered is False
    assert guard_behind.stop < Decimal("100.08")
    assert all(px < 100.08 for px in beh_broker.replaced)


def test_open_bounded_duckdb_retries_transient_readonly_config_race(tmp_path: Path) -> None:
    """Brief read_only=True connection does not fail concurrent read_only=False opener."""
    import threading
    import time as _time

    import duckdb

    from tier0_sota.live.paper_farm import _is_transient_duckdb_config_race, open_bounded_duckdb

    assert _is_transient_duckdb_config_race(
        duckdb.ConnectionException(
            "Connection Error: Can't open a connection to same database file "
            "with a different configuration than existing connections"
        )
    )
    assert _is_transient_duckdb_config_race(duckdb.ConnectionException("unrelated error")) is False

    db_path = tmp_path / "readonly_race.duckdb"
    with open_bounded_duckdb(db_path, read_only=False) as init_conn:
        init_conn.execute("CREATE TABLE t (x INTEGER)")
        init_conn.execute("INSERT INTO t VALUES (42)")

    ro_opened = threading.Event()
    ro_err: list[BaseException] = []

    def _hold_readonly() -> None:
        try:
            with open_bounded_duckdb(db_path, read_only=True) as ro_conn:
                ro_conn.execute("SELECT x FROM t").fetchone()
                ro_opened.set()
                _time.sleep(0.05)
        except BaseException as exc:  # pragma: no cover - surfaced below
            ro_err.append(exc)
            ro_opened.set()

    holder = threading.Thread(target=_hold_readonly, daemon=True)
    holder.start()
    assert ro_opened.wait(timeout=5.0)
    with open_bounded_duckdb(db_path, read_only=False) as rw_conn:
        assert rw_conn.execute("SELECT x FROM t").fetchone() == (42,)
    holder.join(timeout=5.0)
    assert not holder.is_alive()
    assert ro_err == []


def test_wave12_p0_scanner_disarmer_and_tier3_monotonic_clamp() -> None:
    """Upstream DISARMED_FALSE_ALARM/disarm_reasons/score<65 and TIER_3 clamp never bypass."""
    from tier0_sota.live.paper_farm import (
        classify_symbol_liquidity_quality,
        evaluate_mtf_decisive_entry,
    )

    # 1. Monotonic TIER_3 quality clamp ignores high dollar_vol / tight spread if upstream TIER_3.
    q = classify_symbol_liquidity_quality(
        {
            "symbol": "ANDD",
            "last_price": 10.40,
            "dollar_vol": 400_000_000,
            "spread_bps": 4.0,
            "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
        }
    )
    assert q["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert q["live_qty_cap_one"] is True
    assert "UPSTREAM_QUALITY_TIER_3" in q["reasons"]

    # 2. Scanner-disarmed ANDD-style row with rich volume/liquidity keys stays DISARMED_FALSE_ALARM.
    andd_row = {
        "symbol": "ANDD",
        "side": "SELL",
        "last_price": 10.35,
        "dollar_vol": 250_000_000,
        "spread_bps": 5.0,
        "tod_rvol": 3.0,
        "vol_buildup_ratio": 2.0,
        "hidden_volume_ratio": 2.0,
        "darkpool_trf_ratio": 0.40,
        "decisive_setup_mode": "DISARMED_FALSE_ALARM",
        "decisive_confidence_score": 62.0,
        "disarm_reasons": ["SCORE_BELOW_65"],
    }
    res_andd = evaluate_mtf_decisive_entry(andd_row, side="SHORT")
    assert res_andd["admitted"] is False
    assert res_andd["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert res_andd["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert res_andd["decisive_confidence_score"] < Decimal("65")

    # 3. Minimal-key row with upstream disarm_reasons or score < 65 also fails closed cleanly.
    res_min = evaluate_mtf_decisive_entry(
        {"symbol": "SQQQ", "disarm_reasons": ["COUNTER_REGIME_NO_EDGE"]}, side="LONG"
    )
    assert res_min["admitted"] is False
    assert res_min["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert "COUNTER_REGIME_NO_EDGE" in res_min["disarm_reasons"]

    res_low = evaluate_mtf_decisive_entry(
        {"symbol": "SQQQ", "decisive_confidence_score": 61.5}, side="LONG"
    )
    assert res_low["admitted"] is False
    assert res_low["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert "SCORE_BELOW_65" in res_low["disarm_reasons"]


@pytest.mark.parametrize(
    ("label", "fixed_now", "expected_dark", "expected_feed", "wrong_feed"),
    [
        (
            "pre_cutover_2026_12_03_2200_et",
            datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC),
            False,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "dark_window_2026_12_06_2000_et",
            datetime(2026, 12, 7, 1, 0, 0, tzinfo=UTC),
            True,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "dark_window_2026_12_06_2030_et",
            datetime(2026, 12, 7, 1, 30, 0, tzinfo=UTC),
            True,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "dark_window_2026_12_06_2059_et",
            datetime(2026, 12, 7, 1, 59, 0, tzinfo=UTC),
            True,
            DataFeed.BOATS,
            DataFeed.SIP,
        ),
        (
            "post_cutover_sip_2026_12_06_2100_et",
            datetime(2026, 12, 7, 2, 0, 0, tzinfo=UTC),
            False,
            DataFeed.SIP,
            DataFeed.BOATS,
        ),
        (
            "post_cutover_sip_2026_12_07_0100_et",
            datetime(2026, 12, 7, 6, 0, 0, tzinfo=UTC),
            False,
            DataFeed.SIP,
            DataFeed.BOATS,
        ),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_run_execution_sip_23x5_cutover_feed_selection_regimes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    fixed_now: datetime,
    expected_dark: bool,
    expected_feed: DataFeed,
    wrong_feed: DataFeed,
) -> None:
    """run_execution enforces real pre-cutover, dark-window BOATS, and post-cutover SIP 23x5."""
    del label
    ts_ns = _utc_ns(fixed_now)
    assert engine.classify_us_equity_session_et(ts_ns) == "OVERNIGHT"
    assert engine.is_sip_dark_boats_overnight_window_et(ts_ns) is expected_dark
    assert execution.resolve_session_market_feed("OVERNIGHT", ts_ns) == expected_feed

    exec_dir = tmp_path / "exec_regime"
    exec_dir.mkdir()
    stop = threading.Event()
    wrong_delivered = threading.Event()

    class _OvernightBroker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.identity = uuid4()

        def get_account(self):
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self):
            return []

        def get_orders(self, request):
            return []

        def get_asset(self, symbol):
            return SimpleNamespace(tradable=True, attributes=["overnight_tradable"])

        def get_order_by_id(self, order_id, *args):
            return SimpleNamespace(
                id=order_id,
                legs=[],
                status=SimpleNamespace(value="new"),
                filled_qty="0",
                filled_avg_price=None,
            )

    brokers = {acct: _OvernightBroker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(exec_dir, alpaca_clients=brokers)

    class _RecordingQuotes:
        def __init__(self) -> None:
            self.requested_feeds: list[DataFeed] = []

        def get_stock_latest_quote(self, request):
            self.requested_feeds.append(request.feed)
            return {"SOXS": SimpleNamespace(bid_price=57.10, ask_price=57.18, timestamp=fixed_now)}

    quotes = _RecordingQuotes()

    class _RegimeStream:
        def __init__(self, *args, feed: DataFeed) -> None:
            self.feed = feed
            self.subscribed = threading.Event()
            self.callback: Any = None

        def subscribe_trades(self, callback, *symbols) -> None:
            self.callback = callback
            if "SOXS" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if stop.is_set():
                return
            if self.feed == wrong_feed:
                asyncio.run(
                    self.callback(SimpleNamespace(symbol="SOXS", price=57.15, timestamp=fixed_now))
                )
                assert brokers["ALPACA_PA3"].orders == []
                assert quotes.requested_feeds == []
                wrong_delivered.set()
            elif self.feed == expected_feed:
                assert wrong_delivered.wait(15)
                if not stop.is_set():
                    asyncio.run(
                        self.callback(
                            SimpleNamespace(symbol="SOXS", price=57.15, timestamp=fixed_now)
                        )
                    )
                    stop.set()
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()
            wrong_delivered.set()
            self.subscribed.set()

    now_iso = fixed_now.isoformat()
    (exec_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "macro_regime": {"regime": -1},
                "entries": [
                    {
                        "symbol": "SOXS",
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        **MOVER_ADMISSION_EVIDENCE,
                        "bar_close_utc": now_iso,
                        "natr_pct": 0.024,
                        "rvol_normalized": 3.5,
                        "last_price": 57.15,
                        "prior_close": 52.20,
                        "annual_borrow_rate": INVERSE_ETF_ANNUAL_EXPENSE_RATES["SOXS"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", _RegimeStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=quotes)
    )
    _anchor_execution_clock(monkeypatch, fixed_now)
    execution.run_execution(exec_dir, stop=stop)

    assert len(brokers["ALPACA_PA3"].orders) == 1
    # Item 835: the quote is asked for before the account refresh and again after it, on the
    # same feed.
    assert quotes.requested_feeds == [expected_feed, expected_feed]
    status_doc = json.loads(
        (exec_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert status_doc["active_session"] == "OVERNIGHT"
    assert list(status_doc["last_trade_utc"]) == [expected_feed.value]


@pytest.mark.parametrize(
    ("label", "fixed_now"),
    [
        ("sunday_2026_12_06_0015_et", datetime(2026, 12, 6, 5, 15, 0, tzinfo=UTC)),
        ("sunday_2026_12_06_1959_et", datetime(2026, 12, 7, 0, 59, 0, tzinfo=UTC)),
    ],
    ids=lambda val: val if isinstance(val, str) else None,
)
def test_run_execution_sip_23x5_sunday_closed_windows_block_both_feeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, fixed_now: datetime
) -> None:
    """Actual Sunday CLOSED windows on 2026-12-06 reject both BOATS and SIP prints."""
    del label
    ts_ns = _utc_ns(fixed_now)
    assert engine.classify_us_equity_session_et(ts_ns) == "CLOSED"
    assert engine.is_sip_dark_boats_overnight_window_et(ts_ns) is False

    exec_dir = tmp_path / "exec_closed"
    exec_dir.mkdir()
    stop = threading.Event()
    delivered_lock = threading.Lock()
    delivered_feeds: set[DataFeed] = set()

    class _ClosedBroker(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.identity = uuid4()

        def get_account(self):
            return SimpleNamespace(
                id=self.identity,
                status=SimpleNamespace(value="ACTIVE"),
                account_blocked=False,
                trading_blocked=False,
                trade_suspended_by_user=False,
                equity="100000",
                last_equity="100000",
            )

        def get_all_positions(self):
            return []

        def get_orders(self, request):
            return []

        def get_asset(self, symbol):
            return SimpleNamespace(tradable=True, attributes=["overnight_tradable"])

    brokers = {acct: _ClosedBroker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(exec_dir, alpaca_clients=brokers)

    class _RecordingQuotes:
        def __init__(self) -> None:
            self.requested_feeds: list[DataFeed] = []

        def get_stock_latest_quote(self, request):
            self.requested_feeds.append(request.feed)
            return {"SOXS": SimpleNamespace(bid_price=57.10, ask_price=57.18, timestamp=fixed_now)}

    quotes = _RecordingQuotes()

    class _ClosedStream:
        def __init__(self, *args, feed: DataFeed) -> None:
            self.feed = feed
            self.subscribed = threading.Event()
            self.callback: Any = None

        def subscribe_trades(self, callback, *symbols) -> None:
            self.callback = callback
            if "SPY" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if not stop.is_set():
                asyncio.run(
                    self.callback(SimpleNamespace(symbol="SOXS", price=57.15, timestamp=fixed_now))
                )
                with delivered_lock:
                    delivered_feeds.add(self.feed)
                    if delivered_feeds == {DataFeed.BOATS, DataFeed.SIP}:
                        stop.set()
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()
            self.subscribed.set()

    now_iso = fixed_now.isoformat()
    (exec_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now_iso,
                "macro_regime": {"regime": -1},
                "entries": [
                    {
                        "symbol": "SOXS",
                        "extreme_mover_eligible": True,
                        "side": "BUY",
                        "session": "OVERNIGHT",
                        **MOVER_ADMISSION_EVIDENCE,
                        "bar_close_utc": now_iso,
                        "natr_pct": 0.024,
                        "rvol_normalized": 3.5,
                        "last_price": 57.15,
                        "prior_close": 52.20,
                        "annual_borrow_rate": INVERSE_ETF_ANNUAL_EXPENSE_RATES["SOXS"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", _ClosedStream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=quotes)
    )
    _anchor_execution_clock(monkeypatch, fixed_now)
    execution.run_execution(exec_dir, stop=stop)

    assert delivered_feeds == {DataFeed.BOATS, DataFeed.SIP}
    assert all(len(b.orders) == 0 for b in brokers.values())
    assert quotes.requested_feeds == []
    status_doc = json.loads(
        (exec_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert status_doc["active_session"] == "CLOSED"
    assert status_doc["last_trade_utc"] == {}
