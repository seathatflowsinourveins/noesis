"""Deterministic offline tests for Milestone M1: Algo Trader Plus 10k RPM & MTF Sync."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.data.enums import CorporateActionsType, DataFeed
from alpaca.data.requests import CorporateActionsRequest, StockBarsRequest, StockTradesRequest
from alpaca.data.timeframe import TimeFrame
from nautilus_trader.persistence import ParquetDataCatalog
from pydantic import ValidationError
from scripts.backfill_extreme_mover_lake import (
    apply_pit_corporate_action_adjustments,
    run_backfill,
)
from scripts.backfill_extreme_mover_lake import (
    main as backfill_main,
)
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import discovery as disc
from tier0_sota import risk as rk
from tier0_sota.live import execution, paper_farm, scanner

_NY = ZoneInfo("America/New_York")


def _et_ns(day: date, hh: int, mm: int, ss: int = 0) -> int:
    dt = datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=_NY)
    return int(dt.astimezone(UTC).timestamp()) * 1_000_000_000


def test_algo_trader_plus_budgeter_headers_429_and_risk_decoupling() -> None:
    """Budgeter tracks X-RateLimit-* headers via _session.hooks & stays decoupled from risk.py."""
    assert scanner.ALGO_TRADER_PLUS_LIMIT_RPM == 10_000
    clock = {"mono": 100.0, "wall": 1_700_000_000.0}
    waits: list[float] = []

    def _wait(delay: float) -> bool:
        waits.append(delay)
        clock["mono"] += delay
        clock["wall"] += delay
        return True

    budgeter = scanner.AlgoTraderPlusBudgeter(
        limit_rpm=10_000,
        safety_floor=10,
        mono_fn=lambda: clock["mono"],
        wall_fn=lambda: clock["wall"],
        wait_fn=_wait,
    )

    class _FakeSession:
        def __init__(self) -> None:
            self.hooks: dict[str, list[Any]] = {"response": []}

    class _FakeRestClient:
        def __init__(self) -> None:
            self._session = _FakeSession()

    cli = _FakeRestClient()
    budgeter.attach_to_client(cli)
    budgeter.attach_to_client(cli)  # idempotent
    assert len(cli._session.hooks["response"]) == 1

    # Simulate Alpaca response headers (case-insensitive)
    resp_ok = SimpleNamespace(
        status_code=200,
        headers={
            "x-ratelimit-limit": "10000",
            "X-RateLimit-Remaining": "9995",
            "X-RateLimit-Reset": str(clock["wall"] + 15.0),
        },
    )
    cli._session.hooks["response"][0](resp_ok)
    assert budgeter.limit_rpm == 10_000
    assert budgeter.remaining == 9_995
    assert budgeter.headers_seen >= 3

    # Simulate HTTP 429 with X-RateLimit-Reset backoff
    resp_429 = SimpleNamespace(
        status_code=429,
        headers={
            "X-RateLimit-Limit": "10000",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(clock["wall"] + 2.5),
        },
    )
    cli._session.hooks["response"][0](resp_429)
    waited = budgeter.acquire()
    assert waited >= 2.5
    assert waits and waits[0] >= 2.5
    assert budgeter.rate_limit_429_count == 1

    # Verify strict decoupling from risk.ProtectiveExitRateBudget
    trading_budget = rk.ProtectiveExitRateBudget(max_rpm=200)
    assert trading_budget.exit_reserve_rpm == 20
    assert budgeter.snapshot()["decoupled_from_trading_budget"] is True
    # Exhaust market data budgeter locally and verify trading budget stays 100% intact.
    small_budgeter = scanner.AlgoTraderPlusBudgeter(
        limit_rpm=2,
        mono_fn=lambda: clock["mono"],
        wall_fn=lambda: clock["wall"],
        wait_fn=_wait,
    )
    small_budgeter.acquire()
    small_budgeter.acquire()
    assert small_budgeter.acquire() >= 60.0
    assert trading_budget.try_consume(clock["wall"], is_exit=False) is True


def test_paginated_bars_trades_and_corp_actions_never_truncate_trailing_symbols() -> None:
    """next_page_token pagination retrieves all trailing symbols without RESTClient truncation."""
    waits: list[float] = []
    budgeter = scanner.AlgoTraderPlusBudgeter(wait_fn=waits.append)

    class _PagedDataClient:
        def __init__(self) -> None:
            self._session = SimpleNamespace(hooks={"response": []})
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def get(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
            params = dict(data or {})
            self.calls.append((path, params))
            tok = params.get("page_token")
            if path == "/stocks/bars":
                for hook in self._session.hooks["response"]:
                    hook(
                        SimpleNamespace(
                            status_code=200,
                            headers={
                                "X-RateLimit-Limit": "10000",
                                "X-RateLimit-Remaining": "9998",
                                "X-RateLimit-Reset": "1700000060",
                            },
                        )
                    )
                if tok is None:
                    return {
                        "bars": {
                            "MRNA": [
                                {
                                    "t": "2026-10-15T13:30:00Z",
                                    "o": 50.0,
                                    "h": 51.0,
                                    "l": 49.5,
                                    "c": 50.5,
                                    "v": 1000,
                                    "n": 10,
                                    "vw": 50.2,
                                }
                            ]
                        },
                        "next_page_token": "page-2",
                    }
                if tok == "page-2":
                    return {
                        "bars": {
                            "SLGL": [
                                {
                                    "t": "2026-10-15T13:30:00Z",
                                    "o": 180.0,
                                    "h": 190.0,
                                    "l": 179.0,
                                    "c": 189.0,
                                    "v": 50000,
                                    "n": 250,
                                    "vw": 185.0,
                                }
                            ],
                            "ZTRAIL": [
                                {
                                    "t": "2026-10-15T13:31:00Z",
                                    "o": 12.0,
                                    "h": 12.5,
                                    "l": 11.9,
                                    "c": 12.4,
                                    "v": 8000,
                                    "n": 40,
                                    "vw": 12.2,
                                }
                            ],
                        },
                        "next_page_token": None,
                    }
            if path == "/stocks/trades":
                if tok is None:
                    return {
                        "trades": {
                            "MRNA": [
                                {
                                    "t": "2026-10-15T13:30:00.100Z",
                                    "x": "Q",
                                    "p": 50.25,
                                    "s": 100,
                                    "i": 1,
                                    "c": ["@"],
                                    "z": "C",
                                }
                            ]
                        },
                        "next_page_token": "tr-2",
                    }
                return {
                    "trades": {
                        "ZTRAIL": [
                            {
                                "t": "2026-10-15T13:30:01.200Z",
                                "x": "D",
                                "p": 12.30,
                                "s": 500,
                                "i": 2,
                                "c": [],
                                "z": "A",
                            }
                        ]
                    },
                    "next_page_token": None,
                }
            return {}

    dc = _PagedDataClient()
    bars = scanner.fetch_stock_bars_paginated(
        dc,
        StockBarsRequest(
            symbol_or_symbols=["MRNA", "SLGL", "ZTRAIL"],
            timeframe=TimeFrame.Minute,
            start=datetime(2026, 10, 15, 13, 0, tzinfo=UTC),
            end=datetime(2026, 10, 15, 14, 0, tzinfo=UTC),
            limit=500,
        ),
        budgeter=budgeter,
    )
    assert set(bars) == {"MRNA", "SLGL", "ZTRAIL"}
    assert bars["SLGL"][0].close == pytest.approx(189.0)
    assert bars["ZTRAIL"][0].close == pytest.approx(12.4)
    assert budgeter.remaining == 9998

    trades = scanner.fetch_stock_trades_paginated(
        dc,
        StockTradesRequest(
            symbol_or_symbols=["MRNA", "ZTRAIL"],
            start=datetime(2026, 10, 15, 13, 0, tzinfo=UTC),
            end=datetime(2026, 10, 15, 14, 0, tzinfo=UTC),
        ),
        budgeter=budgeter,
    )
    assert set(trades) == {"MRNA", "ZTRAIL"}
    assert trades["ZTRAIL"][0].price == pytest.approx(12.30)

    class _PagedCorpClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def get(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
            assert path == "/corporate-actions"
            params = dict(data or {})
            self.calls.append((path, params))
            tok = params.get("page_token")
            if tok is None:
                return {
                    "corporate_actions": {
                        "reverse_splits": [
                            {
                                "id": "00000000-0000-4000-8000-000000000001",
                                "symbol": "SLGL",
                                "old_cusip": "000000001",
                                "new_cusip": "000000002",
                                "old_rate": 10.0,
                                "new_rate": 1.0,
                                "process_date": "2026-10-12",
                                "ex_date": "2026-10-12",
                            }
                        ]
                    },
                    "next_page_token": "ca-2",
                }
            return {
                "corporate_actions": {
                    "forward_splits": [
                        {
                            "id": "00000000-0000-4000-8000-000000000002",
                            "symbol": "NVDA",
                            "cusip": "67066G104",
                            "old_rate": 1.0,
                            "new_rate": 10.0,
                            "process_date": "2024-06-10",
                            "ex_date": "2024-06-10",
                        }
                    ]
                },
                "next_page_token": None,
            }

    corp_cli = _PagedCorpClient()
    ca = scanner.fetch_corporate_actions_paginated(
        corp_cli,
        CorporateActionsRequest(
            symbols=["SLGL", "NVDA"],
            types=[CorporateActionsType.REVERSE_SPLIT, CorporateActionsType.FORWARD_SPLIT],
            start=date(2024, 1, 1),
            end=date(2026, 10, 15),
            limit=None,
        ),
        budgeter=budgeter,
    )
    assert len(ca["reverse_splits"]) == 1
    assert len(ca["forward_splits"]) == 1
    assert ca["reverse_splits"][0].symbol == "SLGL"
    from requests.models import PreparedRequest

    first_ca_params = corp_cli.calls[0][1]
    assert first_ca_params["symbols"] == "SLGL,NVDA"
    assert first_ca_params["types"] == "reverse_split,forward_split"
    prep = PreparedRequest()
    prep.prepare_url("https://data.alpaca.markets/v1/corporate-actions", first_ca_params)
    assert prep.url is not None
    assert "symbols=SLGL%2CNVDA" in prep.url
    assert "types=reverse_split%2Cforward_split" in prep.url


_SPLIT: dict[str, Any] = {
    "id": "00000000-0000-4000-8000-000000000001",
    "symbol": "MULN",
    "old_cusip": "000000001",
    "new_cusip": "000000002",
    "old_rate": 10,
    "new_rate": 1,
    "process_date": "2026-12-07",
    "ex_date": "2026-12-07",
}


def _scanner_that_gets(tmp_path: Path, split: dict[str, Any]) -> scanner.ExtremeMoverScanner:
    whole = _SPLIT | {"id": "00000000-0000-4000-8000-000000000002", "symbol": "SLGL"}
    answer = {"corporate_actions": {"reverse_splits": [split, whole]}, "next_page_token": None}
    observer: Any = object()  # with an observer, as in production, an error ends the scan
    return scanner.ExtremeMoverScanner(
        corp_actions_client=SimpleNamespace(
            get=lambda path, data: answer, get_corporate_actions=None
        ),
        universe_cache_path=tmp_path / "universe.json",
        observer=observer,
    )


@pytest.mark.parametrize("sent", ["left out", "null", "empty"])
def test_a_split_without_its_cusip_does_not_stop_the_scan(tmp_path: Path, sent: str) -> None:
    """Alpaca always sends processed events, even without required fields such as the CUSIP."""
    split = {k: v for k, v in _SPLIT.items() if k != "new_cusip"}
    split |= {"left out": {}, "null": {"new_cusip": None}, "empty": {"new_cusip": ""}}[sent]
    scan = _scanner_that_gets(tmp_path, split)
    known = scan._load_recent_split_factors(datetime(2026, 12, 7, 15, 0, tzinfo=UTC))
    assert {symbol: record["factor"] for symbol, record in known.items()} == {
        "MULN": 10.0,
        "SLGL": 10.0,
    }


@pytest.mark.parametrize("missing", ["symbol", "old_rate", "new_rate", "ex_date"])
@pytest.mark.parametrize("sent", ["left out", None, "", 0, True])
def test_a_split_without_what_a_price_needs_still_stops_the_scan(
    tmp_path: Path, missing: str, sent: Any
) -> None:
    """The CUSIP is missing too: it is not filled in, and alpaca-py refuses the answer."""
    split = {k: v for k, v in _SPLIT.items() if k not in {missing, "new_cusip"}}
    scan = _scanner_that_gets(tmp_path, split if sent == "left out" else split | {missing: sent})
    with pytest.raises(ValidationError):
        scan._load_recent_split_factors(datetime(2026, 12, 7, 15, 0, tzinfo=UTC))


def test_pit_reverse_split_and_rule612_continuity_across_mtf_intervals() -> None:
    """PIT reverse split adjusts pre-ex_date sub-dollar prices across Rule-612 & 1s..1D."""
    # SLGL pre-split trade at $0.0045 (Rule-612 $0.0001 tick) before 2026-10-12 1:10 split
    # plus post-split trade at $0.0460, plus a future split after 2026-10-15 (must ignore).
    t_pre = _et_ns(date(2026, 10, 9), 10, 0, 0)
    t_post = _et_ns(date(2026, 10, 15), 10, 0, 0)
    trades_df = pl.DataFrame(
        {
            "symbol": ["SLGL", "SLGL"],
            "t_ns": [t_pre, t_post],
            "x": ["Q", "Q"],
            "p": [0.0045, 0.0460],
            "s": [10_000.0, 1_000.0],
            "c": [["@"], ["@"]],
            "i": [1, 2],
            "z": ["C", "C"],
            "u": ["", ""],
        }
    )
    corp_actions = {
        "reverse_splits": [
            {
                "symbol": "SLGL",
                "old_rate": 10.0,
                "new_rate": 1.0,
                "ex_date": "2026-10-12",
            },
            {
                "symbol": "SLGL",
                "old_rate": 5.0,
                "new_rate": 1.0,
                "ex_date": "2026-10-20",  # Future relative to as_of_date=2026-10-15 -> MUST ignore!
            },
        ]
    }
    adj = apply_pit_corporate_action_adjustments(
        trades_df, corp_actions, as_of_date=date(2026, 10, 15), kind="trades"
    )
    assert adj["p"][0] == pytest.approx(0.0450)  # 0.0045 * 10 (crosses $0.01 boundary accurately)
    assert adj["s"][0] == pytest.approx(1_000.0)  # 10,000 / 10
    assert adj["p"][1] == pytest.approx(0.0460)  # post-ex_date untouched

    mtf = scanner.build_mtf_sync_frame(
        adj,
        intervals=scanner.MTF_SYNC_INTERVALS,
        enforce_prewall=True,
        pit_split_adjusted=True,
        source_kind="trades",
    )
    assert mtf.columns == list(scanner.MTF_SYNC_SCHEMA)
    assert set(mtf["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
    assert (mtf["t_close_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all()
    assert bool(mtf["pit_split_adjusted"].all()) is True


def test_sip_23x5_2100_et_handoff_in_scanner_and_execution(tmp_path: Path) -> None:
    """Both scanner.py and execution.py execute 20:00 ET BOATS -> 21:00 ET SIP handoff."""
    # Pre-cutover (2026-11-30): all OVERNIGHT stays BOATS.
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 11, 30), 20, 30)) == (
        DataFeed.BOATS
    )
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 11, 30), 21, 15)) == (
        DataFeed.BOATS
    )
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 12, 1), 2, 0)) == (
        DataFeed.BOATS
    )
    # Post-cutover (>= 2026-12-06): 20:00-20:59 ET is BOATS, >= 21:00 ET & 00:00-03:59 ET is SIP.
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 12, 6), 20, 0)) == (
        DataFeed.BOATS
    )
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 12, 6), 20, 59)) == (
        DataFeed.BOATS
    )
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 12, 6), 21, 0)) == (
        DataFeed.SIP
    )
    assert scanner.resolve_session_market_feed("OVERNIGHT", _et_ns(date(2026, 12, 7), 2, 30)) == (
        DataFeed.SIP
    )
    assert scanner.resolve_session_market_feed("RTH", _et_ns(date(2026, 12, 7), 10, 0)) == (
        DataFeed.SIP
    )

    # Verify scanner.scan() selects BOATS at 20:30 ET and SIP at 21:15 ET on 2026-12-06.
    class _FeedRecordingData:
        def __init__(self) -> None:
            self.feeds_seen: list[DataFeed] = []

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            self.feeds_seen.append(req.feed)
            return SimpleNamespace(data={})

        def get_stock_trades(self, req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            self.feeds_seen.append(req.feed)
            return {}

    data_2030 = _FeedRecordingData()
    sc_2030 = scanner.ExtremeMoverScanner(
        data_client=data_2030,
        enable_full_market_sweep=False,
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "u1.json",
    )
    doc_2030 = sc_2030.scan(now_utc=datetime(2026, 12, 6, 20, 30, tzinfo=_NY).astimezone(UTC))
    assert doc_2030["market_data_feed"] == "boats"
    assert DataFeed.BOATS in data_2030.feeds_seen

    data_2115 = _FeedRecordingData()
    sc_2115 = scanner.ExtremeMoverScanner(
        data_client=data_2115,
        enable_full_market_sweep=False,
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "u2.json",
    )
    doc_2115 = sc_2115.scan(now_utc=datetime(2026, 12, 6, 21, 15, tzinfo=_NY).astimezone(UTC))
    assert doc_2115["market_data_feed"] == "sip"
    assert DataFeed.SIP in data_2115.feeds_seen

    # Verify execution.admit_pending_reverse_on_tick enforces 21:00 ET handoff cleanly.
    sim = FaultInjectingAlpacaSim(paper=True)
    farm = paper_farm.PaperFarmCoordinator(
        tmp_path / "farm", alpaca_clients={acct: sim for acct in paper_farm.ALPACA_LANE_PROFILES}
    )
    dt_2115 = datetime(2026, 12, 6, 21, 15, tzinfo=_NY).astimezone(UTC)
    pending = {
        "SOXS": execution.PendingReverseCandidate(
            source_symbol="SOXL",
            source_side="LONG",
            source_client_id="cid-1",
            reverse_symbol="SOXS",
            reverse_side="LONG",
            reverse_origin="CLIMAX_REVERSE_INVERSE",
            fallback_inverse_symbol="SOXS",
            session="OVERNIGHT",
            natr_pct=Decimal("0.02"),
            spread_bps=Decimal("5.0"),
            trigger_px=Decimal("25.00"),
            armed_at_utc=dt_2115.isoformat(),
            enqueued_at_utc=dt_2115.isoformat(),
            preferred_account="ALPACA_PA1",
        )
    }
    ok_boats, reason_boats = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path / "farm",
        guards={},
        pending_reverses=pending,
        reentry_cooldowns={},
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        data=SimpleNamespace(),
        trade=SimpleNamespace(symbol="SOXS", price=25.0, timestamp=dt_2115),
        now_utc=dt_2115,
    )
    assert (ok_boats, reason_boats) == (False, "SESSION_OR_FEED_MISMATCH")


def test_the_evening_scan_takes_the_usual_volume_from_all_exchanges(tmp_path: Path) -> None:
    """From 20:00 to 21:00 the scan reads the night venue, which has a fraction of the volume."""
    now = datetime(2027, 1, 3, 20, 25, tzinfo=_NY).astimezone(UTC)
    volume = {DataFeed.BOATS: 60_000.0, DataFeed.SIP: 5_000_000.0}

    def bars(req: Any) -> SimpleNamespace:
        days = [
            SimpleNamespace(timestamp=now - timedelta(days=day), volume=volume[req.feed])
            for day in range(20, 0, -1)
        ]
        return SimpleNamespace(data=dict.fromkeys(req.symbol_or_symbols, days))

    cache = tmp_path / "adv20.json"
    sc = scanner.ExtremeMoverScanner(
        data_client=SimpleNamespace(get_stock_snapshot=lambda _req: {}, get_stock_bars=bars),
        trading_client=SimpleNamespace(
            get_all_assets=lambda _req: [
                SimpleNamespace(symbol="NVDA", tradable=True, exchange="NASDAQ")
            ]
        ),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "universe.json",
        adv20_cache_path=cache,
    )
    assert sc.scan(now_utc=now)["market_data_feed"] == "boats"
    # Every scan until midnight takes the volume from this file.
    assert json.loads(cache.read_text())["adv20"]["NVDA"] == volume[DataFeed.SIP]


def test_live_mtf_sync_buffer_and_capability_guarded_stream_sync() -> None:
    """LiveMTFSyncBuffer & sync_market_data_streams support trade-only mocks, batches, and '*'."""
    buf = execution.LiveMTFSyncBuffer()
    t0 = datetime(2026, 10, 15, 14, 0, 0, tzinfo=UTC)
    buf.on_trade(
        SimpleNamespace(symbol="SLGL", price=185.0, size=100, timestamp=t0), feed=DataFeed.SIP
    )
    buf.on_trade(
        SimpleNamespace(symbol="SLGL", price=189.2, size=250, timestamp=t0 + timedelta(seconds=2)),
        feed=DataFeed.SIP,
    )
    buf.on_quote(
        SimpleNamespace(symbol="SLGL", bid_price=188.9, ask_price=189.4, timestamp=t0),
        feed=DataFeed.SIP,
    )
    frame = buf.get_mtf_frame(["SLGL"], enforce_prewall=True)
    assert frame.columns == list(scanner.MTF_SYNC_SCHEMA)
    assert set(frame["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
    q = buf.latest_quote("SLGL")
    assert q is not None and q["spread_bps"] is not None

    # 1. Trade-only mock stream compatibility (no subscribe_bars/quotes).
    class _TradeOnlyStream:
        def __init__(self) -> None:
            self.trades_calls: list[tuple[str, ...]] = []
            self.unsub_calls: list[tuple[str, ...]] = []

        def subscribe_trades(self, _cb: Any, *syms: str) -> None:
            self.trades_calls.append(syms)

        def unsubscribe_trades(self, *syms: str) -> None:
            self.unsub_calls.append(syms)

    t_stream = _TradeOnlyStream()
    watching: set[str] = set()
    added, removed = execution.sync_market_data_streams(
        {DataFeed.SIP: t_stream},
        desired={"SPY", "QQQ", "SLGL"},
        watching=watching,
        trade_callbacks={DataFeed.SIP: lambda _t: None},
        bar_callbacks={DataFeed.SIP: lambda _b: None},
        quote_callbacks={DataFeed.SIP: lambda _q: None},
    )
    assert added == {"SPY", "QQQ", "SLGL"}
    assert removed == set()
    assert t_stream.trades_calls == [("QQQ", "SLGL", "SPY")]

    # 2. Full StockDataStream-capable mock with >1000 batched symbols and '*' wildcard mode.
    class _FullStream:
        def __init__(self) -> None:
            self.calls: dict[str, list[tuple[str, ...]]] = {
                "trades": [],
                "bars": [],
                "updated_bars": [],
                "quotes": [],
            }

        def subscribe_trades(self, _cb: Any, *syms: str) -> None:
            self.calls["trades"].append(syms)

        def subscribe_bars(self, _cb: Any, *syms: str) -> None:
            self.calls["bars"].append(syms)

        def subscribe_updated_bars(self, _cb: Any, *syms: str) -> None:
            self.calls["updated_bars"].append(syms)

        def subscribe_quotes(self, _cb: Any, *syms: str) -> None:
            self.calls["quotes"].append(syms)

    full_s = _FullStream()
    many_syms = {f"SYM{i:04d}" for i in range(1205)}
    watching_many: set[str] = set()
    execution.sync_market_data_streams(
        {DataFeed.SIP: full_s},
        desired=many_syms,
        watching=watching_many,
        trade_callbacks={DataFeed.SIP: lambda _t: None},
        bar_callbacks={DataFeed.SIP: lambda _b: None},
        updated_bar_callbacks={DataFeed.SIP: lambda _u: None},
        quote_callbacks={DataFeed.SIP: lambda _q: None},
        chunk_size=1000,
    )
    assert len(full_s.calls["trades"]) == 2
    assert len(full_s.calls["bars"]) == 2
    assert len(full_s.calls["quotes"]) == 2

    wild_s = _FullStream()
    wild_watch: set[str] = set()
    execution.sync_market_data_streams(
        {DataFeed.SIP: wild_s},
        desired={"*"},
        watching=wild_watch,
        trade_callbacks={DataFeed.SIP: lambda _t: None},
        bar_callbacks={DataFeed.SIP: lambda _b: None},
        quote_callbacks={DataFeed.SIP: lambda _q: None},
        wildcard=True,
    )
    assert wild_s.calls["trades"] == [("*",)]
    assert wild_s.calls["bars"] == [("*",)]
    assert wild_s.calls["quotes"] == [("*",)]


def test_build_mtf_sync_frame_prewall_violation_and_df10_reconciliation(tmp_path: Path) -> None:
    """Pre-wall > 2026-10-15 fails closed and _load_or_fetch_adv20 reconciles df10."""
    postwall_ns = int(datetime(2026, 10, 16, 0, 0, 1, tzinfo=UTC).timestamp()) * 1_000_000_000
    bad_df = pl.DataFrame(
        {
            "symbol": ["SLGL"],
            "t_ns": [postwall_ns],
            "o": [10.0],
            "h": [10.5],
            "l": [9.9],
            "c": [10.2],
            "v": [1000.0],
            "n": [5],
            "vw": [10.1],
        }
    )
    with pytest.raises(disc.PreWallViolationError):
        scanner.build_mtf_sync_frame(bad_df, enforce_prewall=True)

    df10_path = tmp_path / "df10_daily_20d_baselines.parquet"
    pl.DataFrame(
        {
            "symbol": ["SLGL", "SLGL", "MRNA"],
            "trade_date": ["2026-10-14", "2026-10-16", "2026-10-15"],
            "mean_20d_vol": [120_000.0, 999_999.0, 3_500_000.0],
            "mean_20d_dvol": [5_000_000.0, 99_000_000.0, 180_000_000.0],
            "prev_raw_close": [54.78, 999.0, 52.0],
        }
    ).write_parquet(df10_path)

    sc = scanner.ExtremeMoverScanner(
        data_client=SimpleNamespace(get_stock_bars=lambda _req: SimpleNamespace(data={})),
        universe_cache_path=tmp_path / "u.json",
        df10_baselines_path=df10_path,
    )
    adv20 = sc._load_or_fetch_adv20(
        ["SLGL", "MRNA"],
        datetime(2026, 10, 15, 14, 0, tzinfo=UTC),
    )
    assert adv20["SLGL"] == pytest.approx(120_000.0)  # Post-wall 2026-10-16 row ignored!
    assert adv20["MRNA"] == pytest.approx(3_500_000.0)


def test_slgl_extreme_mover_captured_while_aehl_wide_mu_stay_filtered() -> None:
    """SLGL (+245%, 276.4 bps, 79x RVOL, 5/5 MTF) stays TIER_3 armed; AEHL/WIDE/MU stay blocked."""
    slgl_row = {
        "symbol": "SLGL",
        "exchange": "NASDAQ",
        "side": "BUY",
        "last_price": 189.215,
        "prior_close": 54.78,
        "daily_change_pct": 245.41,
        "dollar_vol": 449_991_302.22,
        "spread_bps": 276.4,
        "tod_rvol": 79.03,
        "hidden_volume_ratio": 42.936,
        "historical_edge_tier": "NEUTRAL_PREWALL_EDGE",
        "mtf_summary": {
            "mtf_alignment_score": 100.0,
            "intervals_aligned_long": 5,
            "mtf_sync_state": "STRONG_LONG",
        },
    }
    slgl_dec = scanner.evaluate_decisive_moment_and_quality(
        slgl_row, mtf_sync={"mtf_sync_state": "STRONG_LONG"}, side="BUY"
    )
    assert slgl_dec["confidence_tier"] != "DISARMED_FALSE_ALARM"
    assert slgl_dec["disarm_reasons"] == []
    assert slgl_dec["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert slgl_dec["recommended_cash_alloc_pct"] == 2.0
    # The same mover scores no less while its spread is not known.
    no_spread = scanner.evaluate_decisive_moment_and_quality(slgl_row | {"spread_bps": None})
    assert no_spread["decisive_confidence_score"] >= slgl_dec["decisive_confidence_score"]

    # MU negative prewall edge + wide spread still disarms cleanly.
    mu_dec = scanner.evaluate_decisive_moment_and_quality(
        {
            "symbol": "MU",
            "side": "BUY",
            "last_price": 100.0,
            "daily_change_pct": 4.0,
            "tod_rvol": 4.0,
            "dollar_vol": 60_000_000.0,
            "spread_bps": 45.0,
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        }
    )
    assert mu_dec["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert any("WIDE_SPREAD_NOISE" in r for r in mu_dec["disarm_reasons"])
    assert "NEGATIVE_PREWALL_EDGE" in mu_dec["disarm_reasons"]

    fh, anoms, _ = scanner.compute_first_hint_unusual_volume_movers(
        [
            slgl_row,
            {
                "symbol": "AEHL",
                "exchange": "NASDAQ",
                "last_price": 4.2,
                "daily_change_pct": 180.0,
                "dollar_vol": 30_000_000.0,
                "spread_bps": 119.0,
                "tod_rvol": 18.0,
            },
            {
                "symbol": "WIDE",
                "last_price": 22.0,
                "daily_change_pct": 3.0,
                "dollar_vol": 12_000_000.0,
                "spread_bps": 42.0,
                "tod_rvol": 3.5,
            },
        ],
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
    )
    fh_syms = [r["symbol"] for r in fh]
    assert "SLGL" in fh_syms
    assert "AEHL" not in fh_syms
    assert "WIDE" not in fh_syms
    assert any(a["symbol"] == "AEHL" and a["pre_parabolic"] is False for a in anoms)
    slgl_fh = next(r for r in fh if r["symbol"] == "SLGL")
    assert slgl_fh["critical_extreme_capture"] is True
    assert slgl_fh["confidence_tier"] != "DISARMED_FALSE_ALARM"


def test_sweep_full_market_movers_captures_slgl_rth_extreme_mover(tmp_path: Path) -> None:
    """_sweep_full_market_movers captures SLGL-caliber RTH mover at 276.4 bps spread."""
    now_utc = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)  # 10:30 ET RTH
    snaps = {
        "SLGL": SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=189.215),
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=186.60, ask_price=191.83
            ),  # ~276.4 bps
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=70.0, close=189.215, volume=2_400_000.0, vwap=150.0
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=1), close=54.78, volume=100_000.0
            ),
        )
    }

    class _Trading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [SimpleNamespace(symbol="SLGL", tradable=True, exchange="NASDAQ")]

    class _Data:
        def get_stock_snapshot(self, _req: Any) -> dict[str, Any]:
            return snaps

        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    sc = scanner.ExtremeMoverScanner(
        data_client=_Data(),
        trading_client=_Trading(),
        universe_cache_path=tmp_path / "u.json",
    )
    top_full, top_early, _summary, _meta = sc._sweep_full_market_movers(
        now_utc, "RTH", DataFeed.SIP
    )
    assert any(r["symbol"] == "SLGL" for r in top_full)
    assert any(r["symbol"] == "SLGL" for r in top_early)


def test_backfill_extreme_mover_lake_offline_fixture_and_catalog_e2e(tmp_path: Path) -> None:
    """Offline fixture backfill segregates pre/post-wall, applies PIT splits, writes catalog."""
    fixture_path = tmp_path / "fixture.json"
    pre_day = date(2026, 10, 9)
    post_day = date(2026, 10, 19)
    t_pre_1 = datetime(pre_day.year, pre_day.month, pre_day.day, 10, 0, tzinfo=_NY).astimezone(UTC)
    t_pre_2 = t_pre_1 + timedelta(minutes=1)
    t_post = datetime(post_day.year, post_day.month, post_day.day, 10, 0, tzinfo=_NY).astimezone(
        UTC
    )

    fixture_doc = {
        "bars": {
            "SLGL": [
                {
                    "t": t_pre_1.isoformat(),
                    "o": 5.0,
                    "h": 5.6,
                    "l": 4.9,
                    "c": 5.5,
                    "v": 100_000.0,
                    "n": 400,
                    "vw": 5.3,
                },
                {
                    "t": t_pre_2.isoformat(),
                    "o": 5.5,
                    "h": 6.2,
                    "l": 5.4,
                    "c": 6.1,
                    "v": 150_000.0,
                    "n": 600,
                    "vw": 5.8,
                },
                {
                    "t": t_post.isoformat(),
                    "o": 180.0,
                    "h": 190.0,
                    "l": 175.0,
                    "c": 189.0,
                    "v": 200_000.0,
                    "n": 800,
                    "vw": 184.0,
                },
            ]
        },
        "trades": {
            "SLGL": [
                {
                    "t": (t_pre_1 + timedelta(seconds=5)).isoformat(),
                    "x": "Q",
                    "p": 5.2,
                    "s": 1000.0,
                    "c": ["@"],
                    "i": 101,
                    "z": "C",
                },
                {
                    "t": (t_pre_1 + timedelta(seconds=20)).isoformat(),
                    "x": "D",
                    "p": 5.6,
                    "s": 2000.0,
                    "c": [],
                    "i": 102,
                    "z": "C",
                },
                {
                    "t": (t_post + timedelta(seconds=5)).isoformat(),
                    "x": "Q",
                    "p": 185.0,
                    "s": 500.0,
                    "c": ["@"],
                    "i": 103,
                    "z": "C",
                },
            ]
        },
        "corporate_actions": {
            "reverse_splits": [
                {"symbol": "SLGL", "old_rate": 10.0, "new_rate": 1.0, "ex_date": "2026-10-12"}
            ]
        },
    }
    fixture_path.write_text(json.dumps(fixture_doc), encoding="utf-8")

    prewall_root = tmp_path / "prewall-lake"
    postwall_root = tmp_path / "postwall-holdout"
    catalog_dir = tmp_path / "nautilus-catalog"

    summary = run_backfill(
        symbols=["SLGL"],
        start_date=date(2026, 1, 1),
        end_date=date(2026, 10, 15),
        postwall_end_date=date(2026, 10, 20),
        prewall_root=prewall_root,
        postwall_root=postwall_root,
        include_trades=True,
        write_catalog=True,
        catalog_dir=catalog_dir,
        offline_fixture=fixture_path,
    )
    assert summary["prewall_bars_rows"] == 2
    assert summary["postwall_bars_rows"] == 1
    assert summary["prewall_trades_rows"] == 2
    assert summary["postwall_trades_rows"] == 1
    assert summary["catalog_bars_by_symbol"]["SLGL"] == 2

    # Verify PIT 10x reverse split adjusted pre-wall bars & segregated post-wall bars.
    pre_pq = (
        prewall_root
        / "alpaca-sip"
        / "raw"
        / "bars-1min"
        / "2026-10-09"
        / "extreme_mover_cohort.parquet"
    )
    assert pre_pq.is_file()
    pre_loaded = pl.read_parquet(pre_pq)
    assert pre_loaded["c"][0] == pytest.approx(55.0)
    assert pre_loaded["v"][0] == pytest.approx(10_000.0)
    assert (pre_loaded["t_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all()

    post_pq = (
        postwall_root
        / "alpaca-sip"
        / "raw"
        / "bars-1min"
        / "2026-10-19"
        / "extreme_mover_cohort.parquet"
    )
    assert post_pq.is_file()
    assert not (prewall_root / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-19").exists()

    mtf_pq = prewall_root / "derived" / "mtf-sync" / "SLGL.parquet"
    assert mtf_pq.is_file()
    mtf_df = pl.read_parquet(mtf_pq)
    assert mtf_df.columns == list(scanner.MTF_SYNC_SCHEMA)
    assert set(mtf_df["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
    assert (mtf_df["t_close_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all()

    # Verify BOTH trade-derived 1s/5s/15s/1m@10:00 AND bar-derived 1m@10:01 are present!
    t_pre_1_ns = int(t_pre_1.timestamp()) * 1_000_000_000
    t_pre_2_ns = int(t_pre_2.timestamp()) * 1_000_000_000
    m1_rows = mtf_df.filter(pl.col("interval") == "1m").sort("timestamp_ns")
    assert m1_rows["timestamp_ns"].to_list() == [t_pre_1_ns, t_pre_2_ns]
    assert m1_rows["close"][0] == pytest.approx(56.0)  # trade-derived 1m@10:00 (5.6 * 10)
    assert m1_rows["close"][1] == pytest.approx(61.0)  # bar-derived 1m@10:01 (6.1 * 10)
    assert mtf_df.filter(pl.col("interval").is_in(["1s", "5s", "15s"])).height >= 3

    cat = ParquetDataCatalog(str(catalog_dir))
    assert len(list(cat.instruments())) == 1
    assert len(list(cat.query_bars(identifiers=["SLGL.XNAS-1-MINUTE-LAST-EXTERNAL"]))) == 2

    dry_run = ["--symbols", "SLGL", "--dry-run", "--prewall-root"]
    assert backfill_main([*dry_run, str(tmp_path / "new")]) == 0
    assert not (tmp_path / "new").exists()
    with pytest.raises(FileExistsError, match="--prewall-root"):
        backfill_main([*dry_run, str(prewall_root)])


def test_fetch_stock_trades_paginated_max_total_per_symbol_no_trailing_truncation() -> None:
    """Multi-page multi-symbol trade pagination with cap never drops trailing symbols."""
    calls: list[dict[str, Any]] = []

    class _MultiPageTradesClient:
        def get(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
            assert path == "/stocks/trades"
            params = dict(data or {})
            calls.append(params)
            tok = params.get("page_token")
            if tok is None:
                return {
                    "trades": {
                        "AAA": [
                            {
                                "t": f"2026-10-15T14:00:0{i}.000Z",
                                "x": "Q",
                                "p": 10.0 + i,
                                "s": 100,
                                "i": i,
                                "c": ["@"],
                                "z": "C",
                            }
                            for i in range(6)
                        ]
                    },
                    "next_page_token": "p2",
                }
            if tok == "p2":
                return {
                    "trades": {
                        "BBB": [
                            {
                                "t": f"2026-10-15T14:00:1{i}.000Z",
                                "x": "Q",
                                "p": 20.0 + i,
                                "s": 50,
                                "i": 10 + i,
                                "c": ["@"],
                                "z": "C",
                            }
                            for i in range(5)
                        ],
                        "ZTRAIL": [
                            {
                                "t": f"2026-10-15T14:00:2{i}.000Z",
                                "x": "D",
                                "p": 30.0 + i,
                                "s": 25,
                                "i": 20 + i,
                                "c": [],
                                "z": "A",
                            }
                            for i in range(5)
                        ],
                    },
                    "next_page_token": "p3-unneeded",
                }
            raise AssertionError("Should stop early once AAA, BBB, and ZTRAIL all reach cap=5")

    res = scanner.fetch_stock_trades_paginated(
        _MultiPageTradesClient(),
        StockTradesRequest(
            symbol_or_symbols=["AAA", "BBB", "ZTRAIL"],
            start=datetime(2026, 10, 15, 13, 30, tzinfo=UTC),
            end=datetime(2026, 10, 15, 14, 30, tzinfo=UTC),
        ),
        budgeter=scanner.AlgoTraderPlusBudgeter(wait_fn=lambda _d: None),
        max_total_per_symbol=5,
    )
    assert set(res) == {"AAA", "BBB", "ZTRAIL"}
    assert len(res["AAA"]) == 5
    assert len(res["BBB"]) == 5
    assert len(res["ZTRAIL"]) == 5
    assert len(calls) == 2


def test_build_mtf_sync_frame_non_dataframe_trade_inputs() -> None:
    """build_mtf_sync_frame supports Sequence[dict] and Mapping[str, Sequence] trade inputs."""
    t0 = datetime(2026, 10, 15, 14, 0, 0, tzinfo=UTC)
    seq_trades = [
        {"symbol": "SLGL", "t": t0, "p": 10.0, "s": 100.0},
        {"symbol": "SLGL", "t": t0 + timedelta(seconds=2), "p": 10.5, "s": 200.0},
    ]
    for kind in ("trades", "auto"):
        mtf_seq = scanner.build_mtf_sync_frame(
            seq_trades,
            intervals=scanner.MTF_SYNC_INTERVALS,
            enforce_prewall=True,
            source_kind=kind,  # type: ignore[arg-type]
        )
        assert mtf_seq.columns == list(scanner.MTF_SYNC_SCHEMA)
        assert set(mtf_seq["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
        m1 = mtf_seq.filter(pl.col("interval") == "1m")
        assert m1.height == 1
        assert m1["open"][0] == pytest.approx(10.0)
        assert m1["close"][0] == pytest.approx(10.5)
        assert m1["volume"][0] == 300
        assert m1["trade_count"][0] == 2

    map_trades = {
        "SLGL": [
            {"t": t0, "p": 10.0, "s": 100.0},
            {"t": t0 + timedelta(seconds=10), "p": 11.0, "s": 100.0},
        ]
    }
    for kind in ("auto", "trades"):
        mtf_map = scanner.build_mtf_sync_frame(
            map_trades,
            intervals=scanner.MTF_SYNC_INTERVALS,
            enforce_prewall=True,
            source_kind=kind,  # type: ignore[arg-type]
        )
        assert set(mtf_map["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
        assert mtf_map.filter(pl.col("interval") == "1m")["close"][0] == pytest.approx(11.0)


def test_prewall_2026_10_15_after_hours_boundary_and_holdout_segregation(tmp_path: Path) -> None:
    """2026-10-15 19:00-19:59 ET (23:00-23:59Z) pre-wall clamps cleanly; >= 2026-10-16Z raises."""
    t_2355 = datetime(2026, 10, 15, 23, 55, 0, tzinfo=UTC)
    t_2359 = datetime(2026, 10, 15, 23, 59, 0, tzinfo=UTC)
    t_235930 = datetime(2026, 10, 15, 23, 59, 30, tzinfo=UTC)
    t_post0 = datetime(2026, 10, 16, 0, 0, 0, tzinfo=UTC)

    # 1. scanner.build_mtf_sync_frame succeeds on 23:55Z & 23:59Z across all 8 intervals.
    trades_boundary = pl.DataFrame(
        {
            "symbol": ["SPY", "SPY"],
            "t_ns": [int(t_2355.timestamp()) * 10**9, int(t_2359.timestamp()) * 10**9],
            "p": [580.0, 580.5],
            "s": [100.0, 200.0],
        }
    )
    mtf_trades = scanner.build_mtf_sync_frame(
        trades_boundary,
        intervals=scanner.MTF_SYNC_INTERVALS,
        enforce_prewall=True,
        source_kind="trades",
    )
    assert set(mtf_trades["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
    assert (mtf_trades["t_close_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all()

    bars_boundary = pl.DataFrame(
        {
            "symbol": ["SPY"],
            "t_ns": [int(t_2355.timestamp()) * 10**9],
            "o": [580.0],
            "h": [580.5],
            "l": [579.8],
            "c": [580.2],
            "v": [1000.0],
            "n": [20],
            "vw": [580.1],
        }
    )
    mtf_bars = scanner.build_mtf_sync_frame(
        bars_boundary,
        intervals=scanner.MTF_SYNC_INTERVALS,
        enforce_prewall=True,
        source_kind="bars",
    )
    assert set(mtf_bars["interval"].unique().to_list()) == {"1m", "5m", "15m", "1h", "1D"}
    assert (mtf_bars["t_close_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all()

    # 2. execution.LiveMTFSyncBuffer.get_mtf_frame succeeds at 23:59:30Z across all 8 intervals.
    buf = execution.LiveMTFSyncBuffer()
    buf.on_trade(SimpleNamespace(symbol="SPY", price=580.5, size=100, timestamp=t_235930))
    buf_mtf = buf.get_mtf_frame(["SPY"], intervals=scanner.MTF_SYNC_INTERVALS, enforce_prewall=True)
    assert set(buf_mtf["interval"].unique().to_list()) == set(scanner.MTF_SYNC_INTERVALS)
    assert (buf_mtf["t_close_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all()

    # 3. True post-wall (>= 2026-10-16T00:00:00Z) still fails closed with PreWallViolationError.
    post_bar = pl.DataFrame(
        {
            "symbol": ["SPY"],
            "t_ns": [int(t_post0.timestamp()) * 10**9],
            "o": [580.0],
            "h": [581.0],
            "l": [579.5],
            "c": [580.5],
            "v": [500.0],
            "n": [5],
            "vw": [580.2],
        }
    )
    with pytest.raises(disc.PreWallViolationError):
        scanner.build_mtf_sync_frame(post_bar, enforce_prewall=True, source_kind="bars")

    buf_post = execution.LiveMTFSyncBuffer()
    buf_post.on_trade(SimpleNamespace(symbol="SPY", price=580.5, size=100, timestamp=t_post0))
    with pytest.raises(disc.PreWallViolationError):
        buf_post.get_mtf_frame(["SPY"], intervals=("1m",), enforce_prewall=True)

    # 4. run_backfill handles 23:55Z/23:59Z without crashing and never leaks 23:59Z to postwall.
    t_post_rth = datetime(2026, 10, 16, 14, 0, 0, tzinfo=UTC)
    fix_p = tmp_path / "boundary_fixture.json"
    fix_p.write_text(
        json.dumps(
            {
                "bars": {
                    "SPY": [
                        {
                            "t": t_2355.isoformat(),
                            "o": 580.0,
                            "h": 580.5,
                            "l": 579.8,
                            "c": 580.2,
                            "v": 1000.0,
                            "n": 10,
                            "vw": 580.1,
                        },
                        {
                            "t": t_2359.isoformat(),
                            "o": 580.2,
                            "h": 580.6,
                            "l": 580.1,
                            "c": 580.4,
                            "v": 500.0,
                            "n": 8,
                            "vw": 580.3,
                        },
                        {
                            "t": t_post_rth.isoformat(),
                            "o": 581.0,
                            "h": 581.5,
                            "l": 580.9,
                            "c": 581.2,
                            "v": 800.0,
                            "n": 12,
                            "vw": 581.1,
                        },
                    ]
                },
                "trades": {
                    "SPY": [
                        {
                            "t": t_235930.isoformat(),
                            "x": "Q",
                            "p": 580.45,
                            "s": 50.0,
                            "c": ["@"],
                            "i": 1,
                            "z": "C",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    pre_root = tmp_path / "prewall-lake"
    post_root = tmp_path / "postwall-holdout"
    res = run_backfill(
        symbols=["SPY"],
        start_date=date(2026, 10, 15),
        end_date=date(2026, 10, 15),
        postwall_end_date=date(2026, 10, 16),
        prewall_root=pre_root,
        postwall_root=post_root,
        include_trades=True,
        offline_fixture=fix_p,
    )
    assert res["prewall_bars_rows"] == 1
    assert res["postwall_bars_rows"] == 1
    assert not (post_root / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15").exists()
    post_16_pq = (
        post_root
        / "alpaca-sip"
        / "raw"
        / "bars-1min"
        / "2026-10-16"
        / "extreme_mover_cohort.parquet"
    )
    assert post_16_pq.is_file()
    assert pl.read_parquet(post_16_pq)["t_ns"].to_list() == [int(t_post_rth.timestamp()) * 10**9]


def test_a_second_rebuild_cannot_replace_the_prices_of_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A day file holds the symbols of one run, so every rebuild needs folders of its own."""
    bar = {"o": 10, "h": 10, "l": 10, "c": 10, "v": 5, "n": 1, "vw": 10}
    bars = [bar | {"t": f"2026-10-{day}T15:00:00+00:00"} for day in ("09", "16")]
    fixture = tmp_path / "fixture.json"
    rebuild = partial(run_backfill, symbols=["BBBB"], offline_fixture=fixture)
    # One folder three ways: from the home folder, absolute and relative.
    first, second = Path("~/first/prewall-lake"), Path("~/second/prewall-lake")
    holdout, end = tmp_path / "first/postwall-holdout", date(2026, 10, 16)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # the home folder on Windows
    monkeypatch.chdir(tmp_path)
    catalog = Path("first")  # the other two lie in it

    def answer(path: str, data: dict[str, Any]) -> dict[str, Any]:
        """The first run still downloads: a second one stops before it opens its fixture."""
        with pytest.raises(FileExistsError, match="--prewall-root"):
            rebuild(prewall_root=first)
        with pytest.raises(FileExistsError, match="--postwall-root"):
            rebuild(prewall_root=second, postwall_root=holdout, postwall_end_date=end)
        with pytest.raises(FileExistsError, match="--catalog-dir"):
            rebuild(prewall_root=second, catalog_dir=catalog, write_catalog=True)
        return {"bars": {"AAAA": bars}, "next_page_token": None}

    client = SimpleNamespace(get=answer)
    run_backfill(
        symbols=["AAAA"],
        prewall_root=first,
        postwall_end_date=end,
        write_catalog=True,
        catalog_dir=catalog,
        data_client=client,
        corp_actions_client=client,
    )
    stored = pl.read_parquet(tmp_path / "first/*/alpaca-sip/raw/bars-1min/*/*.parquet")
    assert stored["symbol"].to_list() == ["AAAA", "AAAA"]
    with pytest.raises(FileNotFoundError):
        rebuild(prewall_root=second)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["first"]  # nothing is left behind
    # A folder that this run does not write to may be in use.
    fixture.write_text(json.dumps({"bars": {"BBBB": bars}}), encoding="utf-8")
    rebuild(prewall_root=second, postwall_root=holdout, catalog_dir=catalog)
    assert len(list(tmp_path.glob("second/prewall-lake/alpaca-sip/raw/*/*/*.parquet"))) == 1


def test_first_hint_top_level_negative_prewall_edge_never_leaks_tier_a() -> None:
    """Top-level row['historical_edge_tier'] == 'NEGATIVE_PREWALL_EDGE' stays disarmed."""
    nege_row = {
        "symbol": "NEGE",
        "exchange": "NASDAQ",
        "side": "BUY",
        "last_price": 50.0,
        "daily_change_pct": 80.0,
        "dollar_vol": 100_000_000.0,
        "spread_bps": 200.0,
        "tod_rvol": 80.0,
        "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        "mtf_summary": {"mtf_alignment_score": 100.0, "intervals_aligned_long": 5},
    }
    fh, anoms, _ = scanner.compute_first_hint_unusual_volume_movers(
        [nege_row],
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
    )
    assert fh == []
    assert len(anoms) == 1
    assert anoms[0]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    assert anoms[0]["critical_extreme_capture"] is False
    assert anoms[0]["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert "NEGATIVE_PREWALL_EDGE" in anoms[0]["disarm_reasons"]


def test_pit_corporate_action_dedup_and_budgeter_weakref() -> None:
    """Duplicate split events are deduplicated and budgeter avoids id(client) tracking."""
    t_pre = _et_ns(date(2026, 10, 9), 10, 0, 0)
    t_post = _et_ns(date(2026, 10, 15), 10, 0, 0)
    bars_df = pl.DataFrame(
        {
            "symbol": ["SLGL", "SLGL"],
            "t_ns": [t_post, t_pre],  # intentionally unsorted to verify order preservation
            "o": [50.0, 5.0],
            "h": [51.0, 5.5],
            "l": [49.0, 4.8],
            "c": [50.5, 5.2],
            "v": [1_000.0, 10_000.0],
            "n": [10, 20],
            "vw": [50.2, 5.1],
        }
    )
    dup_ca = {
        "reverse_splits": [
            {
                "id": "split-1",
                "symbol": "SLGL",
                "old_rate": 10.0,
                "new_rate": 1.0,
                "ex_date": "2026-10-12",
            },
            {
                "id": "split-1",
                "symbol": "SLGL",
                "old_rate": 10.0,
                "new_rate": 1.0,
                "ex_date": "2026-10-12",
            },
            {
                "symbol": "SLGL",
                "old_rate": 10.0,
                "new_rate": 1.0,
                "ex_date": "2026-10-12",
            },
        ]
    }
    adj = apply_pit_corporate_action_adjustments(
        bars_df, dup_ca, as_of_date=date(2026, 10, 15), kind="bars"
    )
    # Row 0 (post-split) untouched; row 1 (pre-split) multiplied exactly once by 10.0 (not 1000x).
    assert adj["t_ns"].to_list() == [t_post, t_pre]
    assert adj["c"][0] == pytest.approx(50.5)
    assert adj["c"][1] == pytest.approx(52.0)
    assert adj["v"][1] == pytest.approx(1_000.0)

    budgeter = scanner.AlgoTraderPlusBudgeter(wait_fn=lambda _d: None)
    assert not hasattr(budgeter, "_attached_client_ids")
    cli = SimpleNamespace(_session=SimpleNamespace(hooks={"response": []}))
    budgeter.attach_to_client(cli)
    assert getattr(cli._session, "_tier0_budgeter_attached", False) is True
