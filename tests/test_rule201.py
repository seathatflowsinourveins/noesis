"""Offline Rule 201 scan, recovery and order-boundary contracts."""

import json
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests import test_execution_pyramid_protection as pyramid
from tests import test_live_tiers as tiers

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as farm
from tier0_sota.live import scanner as scan

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
NOW = datetime(2025, 12, 1, 20, 45, tzinfo=UTC)
OPEN = NOW.replace(hour=14, minute=30)
FRIDAY = OPEN - timedelta(days=3)
D = Decimal


class Bars:
    def __init__(self, drop: datetime | None = None):
        self.drop = drop
        self.calls = []

    def get_stock_bars(self, req: Any) -> Any:
        self.calls.append(req)
        start = req.start.replace(tzinfo=UTC)
        end = req.end.replace(tzinfo=UTC)
        if str(req.timeframe) == str(scan.TimeFrame.Day):
            return {"ABC": [SimpleNamespace(timestamp=start, close=100)]}
        return {
            "ABC": [
                SimpleNamespace(timestamp=t, low=90 if t == self.drop else 95, close=99)
                for i in range(int((end - start).total_seconds() / 60) + 1)
                if (t := start + timedelta(minutes=i))
            ]
        }


def evidence(client: Bars, prior: float | None = 100) -> dict[str, Any]:
    scanner = scan.ExtremeMoverScanner(data_client=client)
    return scanner._ssr_evidence(["ABC"], NOW, {"ABC": prior} if prior else {}, {}, False)["ABC"]


@pytest.mark.parametrize(
    "drop,expected",
    [
        (OPEN + timedelta(minutes=5), "active"),
        (OPEN + timedelta(minutes=30), "active"),
        (OPEN - timedelta(minutes=1), "clear"),
        (FRIDAY + timedelta(minutes=210), "clear"),
        (FRIDAY + timedelta(minutes=209), "active"),
    ],
)
def test_window(drop: datetime, expected: str) -> None:
    client = Bars(drop)
    row = evidence(client)
    assert len(client.calls) == 3
    assert row["ssr_status"] == expected, row["ssr_windows"]
    assert row["ssr_active"] == (expected == "active")
    assert row["ssr_source"] == "estimate"
    if drop < FRIDAY + timedelta(minutes=210):
        assert row["ssr_active_until_date"] == "2025-12-01"


def test_partial_minute_and_rollover() -> None:
    bars = Bars()
    scanner = scan.ExtremeMoverScanner(data_client=bars)
    before = scanner._ssr_evidence(["ABC"], OPEN + timedelta(seconds=59), {"ABC": 100}, {}, False)[
        "ABC"
    ]
    assert before["ssr_status"] == "clear"
    assert before["ssr_windows"][1]["minutes"] == 0 and len(bars.calls) == 2
    quote = {"ABC": {"latest_trade_timestamp_utc": NOW.isoformat(), "last_price": 90}}
    assert (
        scanner._ssr_evidence(["ABC"], NOW, {"ABC": 100}, {}, False, snapshots=quote)["ABC"][
            "ssr_status"
        ]
        == "active"
    )

    class DailyPair(Bars):
        def get_stock_bars(self, req: Any) -> Any:
            history = super().get_stock_bars(req)
            if str(req.timeframe) == str(scan.TimeFrame.Day):
                history["ABC"].append(SimpleNamespace(timestamp=FRIDAY, close=100))
            return history

    scanner = scan.ExtremeMoverScanner(data_client=DailyPair(OPEN))
    overnight = NOW + timedelta(hours=5)
    assert (
        scanner._ssr_evidence(["ABC"], overnight, None, {}, False)["ABC"]["ssr_active_until_date"]
        == "2025-12-02"
    )


def test_missing_prior_close() -> None:
    assert evidence(Bars(OPEN), None)["ssr_status"] == "unknown"


def test_clear_requires_fresh_complete_symbol_evidence(tmp_path: Path) -> None:
    row = {"symbol": "ABC", **evidence(Bars())}
    doc = {"generated_at_utc": NOW.isoformat(), "entries": [row], "ssr_active_symbols": {}}
    path = tmp_path / "live_whole_market_movers_manifest.json"

    def status() -> str:
        return farm.resolve_ssr_status("abc", now=NOW, root=tmp_path)

    assert status() == "unknown"
    for raw in ("", "{}", "{bad", json.dumps({"ssr_active_symbols": {}})):
        path.write_text(raw)
        assert status() == "unknown"
    path.write_text(json.dumps(doc))
    assert status() == "clear"
    assert (
        farm.resolve_ssr_status("abc", now=NOW, root=tmp_path, symbols={"abc": "??"}) == "unknown"
    )
    assert farm.resolve_ssr_status("abc", now=NOW + timedelta(hours=1), root=tmp_path) == "unknown"
    for key in ("ssr_source", "ssr_windows", "ssr_as_of_utc", "symbol"):
        path.write_text(json.dumps(doc | {"entries": [{**row, key: None}]}))
        assert status() == "unknown"
    path.write_text(json.dumps(doc | {"ssr_active_symbols": {"abc": "2025-12-01"}}))
    assert farm.resolve_ssr_status("ABC", now=NOW, root=tmp_path, active=False) == "active"


CLOSE = datetime(2025, 12, 2, 21, tzinfo=UTC)


class Sparse:
    """Exercise the raw response and the page token used by StockHistoricalDataClient."""

    def __init__(self, case: str = "clear") -> None:
        self.case = case
        self.requests: list[dict[str, Any]] = []

    def get(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        assert path == "/stocks/bars"
        self.requests.append(data)
        start = datetime.fromisoformat(data["start"])
        daily = str(data["timeframe"]) == "1Day"
        next_page = None

        def raw(stamp: datetime) -> dict[str, Any]:
            return {
                "t": stamp.isoformat(),
                "o": 98,
                "h": 101,
                "l": 95,
                "c": 100,
                "v": 100,
                "n": 1,
                "vw": 99,
            }

        if daily:
            bars = [raw(start)]
            if self.case == "daily_token":
                next_page = "more"
        else:
            assert datetime.fromisoformat(data["end"]) == start + timedelta(minutes=389)
            bars = [raw(start + timedelta(minutes=9 * i)) for i in range(40)]
            if start.date() != CLOSE.date() and self.case == "prior_token":
                next_page = "more"
            if start.date() == CLOSE.date():
                if self.case in ("trigger", "token_trigger", "invalid_trigger") and data[
                    "symbols"
                ].startswith("ABC"):
                    bars[7]["l"] = 90
                if self.case in ("token", "token_trigger"):
                    next_page = "more"
                if self.case == "invalid":
                    bars[19]["l"] = 0
                if self.case == "nan":
                    bars[19]["l"] = float("nan")
                if self.case in ("absent", "invalid_trigger"):
                    del bars[19]["l"]
                if self.case == "empty":
                    bars.clear()
                if self.case == "failed":
                    raise OSError("unavailable")
        return {"bars": {s: bars for s in data["symbols"].split(",")}, "next_page_token": next_page}


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("clear", "clear"),
        ("trigger", "active"),
        ("token", "unknown"),
        ("token_trigger", "active"),
        ("invalid_trigger", "active"),
        ("prior_token", "unknown"),
        ("daily_token", "unknown"),
        ("invalid", "unknown"),
        ("absent", "unknown"),
        ("nan", "unknown"),
        ("empty", "unknown"),
        ("failed", "unknown"),
        ("quota", "unknown"),
    ],
)
def test_sparse_session(tmp_path: Path, case: str, expected: str) -> None:
    client = Sparse(case)
    budget = scan.AlgoTraderPlusBudgeter(limit_rpm=1 if case == "quota" else 10000)
    scanner = scan.ExtremeMoverScanner(data_client=client, market_data_budgeter=budget)
    row = scanner._ssr_evidence(["ABC"], CLOSE, {"ABC": 100}, {}, False)["ABC"]
    assert len(client.requests) == (0 if case == "quota" else 3)
    assert row["ssr_status"] == expected
    if case in ("clear", "trigger"):
        assert [(w["minutes"], w["complete"]) for w in row["ssr_windows"]] == [
            (40, True),
            (40, True),
        ]
    if case in (
        "token",
        "token_trigger",
        "invalid",
        "absent",
        "nan",
        "failed",
        "quota",
        "invalid_trigger",
    ):
        assert row["ssr_windows"][1]["complete"] is False
    if case in ("daily_token", "prior_token"):
        assert row["ssr_windows"][0]["complete"] is False
    if case == "empty":
        assert row["ssr_windows"][1]["minutes"] == 0 and not row["ssr_windows"][1]["complete"]
    (tmp_path / tiers._SCAN_MANIFEST).write_text(
        json.dumps(
            {
                "generated_at_utc": CLOSE.isoformat(),
                "entries": [dict(row, symbol="ABC")],
                "ssr_active_symbols": {},
            }
        )
    )
    assert farm.resolve_ssr_status("ABC", now=CLOSE, root=tmp_path) == expected


def test_sparse_snapshot_low(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client(Sparse):
        def get_stock_snapshot(self, request: Any) -> Any:
            return {
                "ABC": SimpleNamespace(
                    latest_trade=SimpleNamespace(timestamp=CLOSE, price=99),
                    latest_quote=SimpleNamespace(timestamp=CLOSE, bid_price=98.99, ask_price=99.01),
                    minute_bar=SimpleNamespace(timestamp=CLOSE - timedelta(minutes=1), low=89),
                    previous_daily_bar=SimpleNamespace(timestamp=OPEN, close=100, volume=500000),
                )
            }

    monkeypatch.setattr(scan.ExtremeMoverScanner, "_load_nms_universe", lambda *_: {"ABC": "NYSE"})
    monkeypatch.setattr(scan.ExtremeMoverScanner, "_load_or_fetch_adv20", lambda *_: {})
    scanner = scan.ExtremeMoverScanner(data_client=Client(), enable_full_market_sweep=True)
    *_, snapshots = scanner._sweep_full_market_movers(CLOSE, "RTH", scan.DataFeed.SIP)
    assert snapshots["ABC"]["last_price"] == 99
    row = scanner._ssr_evidence(["ABC"], CLOSE, {"ABC": 100}, {}, False, snapshots=snapshots)["ABC"]
    assert row["ssr_status"] == "active"
    assert row["ssr_windows"][1]["low"] == 89
    assert row["ssr_windows"][1]["minutes"] == 41
    for stamp in (CLOSE, CLOSE - timedelta(hours=7)):
        snapshots["ABC"]["minute_bar_timestamp_utc"] = stamp.isoformat()
        row = scanner._ssr_evidence(["ABC"], CLOSE, {"ABC": 100}, {}, False, snapshots=snapshots)[
            "ABC"
        ]
        assert row["ssr_status"] == "clear"


def test_sparse_thread_order() -> None:
    class Reordered(Sparse):
        def __init__(self, delay_today: bool):
            super().__init__("trigger")
            self.delay_today = delay_today
            self.ready = threading.Event()
            self.done: list[bool] = []
            self.threads: set[int] = set()

        def get(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
            self.threads.add(threading.get_ident())
            result = super().get(path, data)
            if str(data["timeframe"]) == "1Min" and data["symbols"].startswith("ABC"):
                today = datetime.fromisoformat(data["start"]).date() == CLOSE.date()
                if today == self.delay_today:
                    assert self.ready.wait(timeout=5)
                self.done.append(today)
                self.ready.set()
            return result

    symbols = ["ABC"] + [f"S{i}" for i in range(89)]
    results = []
    for delay in (False, True):
        client = Reordered(delay)
        scanner = scan.ExtremeMoverScanner(data_client=client)
        rows = scanner._ssr_evidence(symbols, CLOSE, dict.fromkeys(symbols, 100.0), {}, False)
        assert client.done == [not delay, delay]
        assert list(rows) == symbols and len(client.requests) == 9
        assert 2 <= len(client.threads) <= 4
        assert [row["ssr_status"] for row in rows.values()] == ["active"] * 25 + ["clear"] * 65
        results.append(rows)
    assert results[0] == results[1]


@pytest.mark.parametrize("problem", ["gap", "error", "quota"])
def test_partial_history_cannot_clear(problem: str) -> None:
    class Partial(Bars):
        def get_stock_bars(self, req: Any) -> Any:
            if problem == "error":
                raise OSError("missing page")
            result = super().get_stock_bars(req)
            if str(req.timeframe) == str(scan.TimeFrame.Minute):
                result["ABC"].clear()
            return result

    bars = Partial()
    budget = scan.AlgoTraderPlusBudgeter(limit_rpm=1 if problem == "quota" else 10000)
    scanner = scan.ExtremeMoverScanner(data_client=bars, market_data_budgeter=budget)
    row = scanner._ssr_evidence(["ABC"], NOW, {"ABC": 100}, {}, False)["ABC"]
    assert row["ssr_status"] == "unknown"
    assert not row["ssr_active"] and row["ssr_active_until_date"] is None
    if problem == "quota":
        assert not bars.calls


def test_reader_rechecks_window(tmp_path: Path) -> None:
    doc = tiers._clear_ssr(NOW, "ABC")
    row = doc["ssr_by_symbol"]["ABC"]
    path = tmp_path / "live_whole_market_movers_manifest.json"
    doc["generated_at_utc"] = NOW.isoformat()
    for key, bad in (
        ("minutes", 0),
        ("minutes", 391),
        ("complete", False),
        ("complete", 1),
        ("prior_close", None),
        ("prior_close_date", "2025-11-21"),
        ("low", 89),
        ("start", ""),
        ("end", ""),
    ):
        for window in row["ssr_windows"]:
            old = window[key]
            window[key] = bad
            path.write_text(json.dumps(doc))
            assert farm.resolve_ssr_status("ABC", root=tmp_path, now=NOW) == "unknown"
            window[key] = old
    path.write_text(json.dumps(doc))
    assert farm.resolve_ssr_status("ABC", root=tmp_path, now=NOW + timedelta(seconds=89)) == "clear"
    assert (
        farm.resolve_ssr_status("ABC", root=tmp_path, now=NOW + timedelta(seconds=90)) == "unknown"
    )
    # A scan 59 seconds into a minute has the same 90-second lifetime.
    late = NOW + timedelta(seconds=59)
    scanner = scan.ExtremeMoverScanner(data_client=Bars())
    record = scanner._ssr_evidence(["ABC"], late, {"ABC": 100}, {}, False)["ABC"]
    assert record["ssr_as_of_utc"] == late.isoformat()
    path.write_text(
        json.dumps(
            {
                "generated_at_utc": late.isoformat(),
                "entries": [dict(record, symbol="ABC")],
                "ssr_active_symbols": {},
            }
        )
    )
    for seconds, expected in ((-1, "unknown"), (0, "clear"), (89, "clear"), (90, "unknown")):
        assert (
            farm.resolve_ssr_status("ABC", root=tmp_path, now=late + timedelta(seconds=seconds))
            == expected
        )
    path.write_text(json.dumps(doc))
    ledger = tmp_path / scan.DEFAULT_SSR_STATE_FILENAME
    ledger.mkdir()
    assert farm.resolve_ssr_status("ABC", root=tmp_path, now=NOW) == "unknown"
    ledger.rmdir()
    ledger.write_text("{")
    assert farm.resolve_ssr_status("ABC", root=tmp_path, now=NOW) == "unknown"


@pytest.mark.parametrize(
    "tape,code,active",
    [("A", "E", True), ("B", "E", True), ("C", "E", False), ("O", "E", False), ("A", "3", False)],
)
def test_official_status_and_restart(tmp_path: Path, tape: str, code: str, active: bool) -> None:
    status = scan.TradingStatus(
        "ABC", {"sc": code, "rc": "E", "sm": "", "rm": "", "z": tape, "t": FRIDAY}
    )
    path = tmp_path / scan.DEFAULT_SSR_STATE_FILENAME
    scanner = scan.ExtremeMoverScanner(ssr_state_path=path)
    scanner.observe_trading_status(status, received=FRIDAY)
    scanner = scan.ExtremeMoverScanner(ssr_state_path=path)
    persisted = scan.load_persisted_ssr_active_map(
        path, as_of_date=NOW.date(), official=scanner._official_ssr
    )
    row = scanner._ssr_evidence(["ABC"], NOW, {}, persisted, False)["ABC"]
    assert row["ssr_source"] == ("official" if active else "estimate")
    assert row["ssr_feed"] == ("cta_status" if active else "sip_1m")
    assert farm.resolve_ssr_status("ABC", now=NOW, root=tmp_path) == (
        "active" if active else "unknown"
    )
    assert farm.resolve_ssr_status("ABC", now=NOW + timedelta(days=1), root=tmp_path) == "unknown"


class Broker:
    def __init__(self, live: bool = False) -> None:
        self.paper = not live
        self.sent: list[Any] = []

    def submit_order(self, request: Any) -> Any:
        self.sent.append(request)
        return SimpleNamespace(id="order", status="accepted", legs=[])

    def get_order_by_id(self, order_id: str) -> Any:
        return SimpleNamespace(
            id=order_id, symbol="ABC", status="new", replaced_by=None, filled_qty="0"
        )

    def replace_order_by_id(self, order_id: str, request: Any) -> Any:
        self.sent.append(request)
        return SimpleNamespace(id="updated", client_order_id="new")


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(
    "origin", ["DIRECT_SHORT_ETB", "TREND_ALIGNED_SHORT_REENTRY", "PEAK_CLIMAX_AUTO_REVERSE"]
)
def test_unknown_entry(tmp_path: Path, live: bool, origin: str) -> None:
    spy = Broker(live)
    client: Any = tiers._live_sim(session="RTH", start=NOW) if live else spy
    if live:
        client.submit_order = spy.submit_order
    lane = (tiers._live_lane if live else tiers._paper_lane)(
        tmp_path, client, start_equity=D("100000")
    )
    lane.equity_verified_at = NOW.timestamp()
    result = lane.submit_guarded_entry(
        symbol="ABC",
        side="SHORT",
        ref_price=D("90"),
        origin=origin,
        entry_authority="OWNER_LINEAGE",
        now_s=NOW.timestamp(),
        best_bid=D("90"),
        best_ask=D("90.02"),
        quote_time=NOW,
    )
    if live:
        assert result is None and not spy.sent
        assert lane.counters["ssr_short_entry_blocks"] == 1
    else:
        assert result and result["ssr_tag"] == "SSR_STATUS_UNKNOWN"
        assert lane.counters["SSR_STATUS_UNKNOWN:2025-12-01"] == 1
        assert len(spy.sent) == 1
        assert isinstance(spy.sent[0], ex.LimitOrderRequest)
        assert D(str(spy.sent[0].limit_price)) == D("90.01")


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("kind", ["long", "exit", "stop", "cover"])
def test_non_short_bypasses_ssr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool, kind: str
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected SSR lookup")

    monkeypatch.setattr(farm, "resolve_ssr_status", forbidden)
    monkeypatch.setattr(ex, "resolve_ssr_status", forbidden)
    spy = Broker(live)
    client: Any = tiers._live_sim(session="RTH", start=NOW) if live else spy
    if live:
        client.submit_order = spy.submit_order
    lane = (tiers._live_lane if live else tiers._paper_lane)(
        tmp_path, client, start_equity=D("100000")
    )
    lane.equity_verified_at = NOW.timestamp()
    if kind == "long":
        lane.submit_guarded_entry(
            symbol="ABC",
            side="LONG",
            ref_price=D("90"),
            entry_authority="OWNER_LINEAGE",
            now_s=NOW.timestamp(),
        )
    elif kind == "stop":
        lane.broker_submit(tiers._sell_stop("ABC", 1, 89), intent="PROTECTIVE")
    else:
        lane.broker_submit(
            ex.LimitOrderRequest(
                symbol="ABC",
                qty=1,
                side=ex.OrderSide.BUY if kind == "cover" else ex.OrderSide.SELL,
                limit_price=90,
                time_in_force=ex.TimeInForce.DAY,
            ),
            intent="PROTECTIVE",
        )
    assert len(spy.sent) == 1


@pytest.mark.parametrize(
    "bid,ask,age", [(95, None, 1), (95, 94, 1), (0, 96, 1), (95, 96, 6), (95, 96, -1)]
)
def test_no_quote(
    tmp_path: Path, bid: int, ask: int | None, age: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ex, "is_live_micro_1share_enabled", lambda: True)
    spy = Broker()
    lane = tiers._paper_lane(tmp_path, spy, start_equity=D("100000"))
    stamp = NOW - timedelta(seconds=age)
    result = lane.submit_guarded_entry(
        symbol="ABC",
        side="SHORT",
        ref_price=D(95),
        now_s=NOW.timestamp(),
        best_bid=D(bid),
        best_ask=D(ask) if ask else None,
        quote_time=stamp,
    )
    assert result is None and not spy.sent
    assert lane.counters["SSR_NO_QUOTE:2025-12-01"] == 1
    assert not lane.counters.get("ssr_short_entry_blocks")
    for live in (False, True):
        if live:
            sim = tiers._live_sim(session="RTH", start=NOW)
            monkeypatch.setattr(sim, "get_order_by_id", spy.get_order_by_id)
            monkeypatch.setattr(sim, "replace_order_by_id", spy.replace_order_by_id)
            lane = tiers._live_lane(tmp_path, sim, start_equity=D("100000"))
        for active in (False, True):
            repeg = ex.PendingEntryRepeg(
                lane=lane,
                symbol="ABC",
                side="SHORT",
                client_order_id="cid",
                broker_order_id="order",
                session="RTH",
                initial_limit_price=D("96.05"),
                current_limit_price=D("96.05"),
                hard_limit_price=D("95.80"),
                max_repegs=1,
                cadence_secs=0,
                last_repeg_mono=0,
                ssr_active=active,
            )
            data = SimpleNamespace(
                get_stock_latest_quote=lambda _: {
                    "ABC": SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=stamp)
                }
            )
            assert (
                ex.reconcile_pending_entry_repeg(
                    repeg, data=data, feed=scan.DataFeed.SIP, now_mono=10, now_s=NOW.timestamp()
                )
                == "SSR_NO_QUOTE"
            )
            assert (
                not spy.sent
                and repeg.current_limit_price == D("96.05")
                and repeg.repeg_count == 1
                and repeg.completed
            )
        assert lane.counters["SSR_REPRICE_SKIPPED:2025-12-01"] == 2


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("trigger", [True, False])
def test_add_explicit_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool, trigger: bool
) -> None:
    moment = OPEN + timedelta(minutes=35)
    monkeypatch.setattr(pyramid, "_NOW", moment)
    _, guard, sim = pyramid._covered(tmp_path, live=live, short=True)
    if trigger:
        (tmp_path / tiers._SCAN_MANIFEST).write_text(
            json.dumps({"ssr_active_symbols": {"nvda": "2025-12-01"}})
        )
    guard.last_stop_replace_mono = guard.last_pyramid_mono = 0
    result = ex.execute_house_money_pyramid_tranche(
        guard.lane,
        guard,
        session="RTH",
        now_utc=moment,
        quote_price=D("95"),
        spread_bps=D("2"),
        macro_regime=-1,
        conviction_score=D(90),
        realized_vol_annual=D("0.15"),
        stress_vix_level=D(16),
        entry_authority=guard.entry_authority,
        coverage_snapshot=pyramid._flat(moment) | {"observed_mono": ex.time.monotonic()},
        ssr_active=False,
        best_bid=D(95),
        best_ask=D("95.02"),
        quote_time=moment,
    )
    if live or trigger:
        assert not sim.calls("submit_order")
        assert result["reason"] == (
            "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB" if trigger else "SSR_STATUS_UNKNOWN"
        )
    else:
        assert guard.lane.counters["SSR_STATUS_UNKNOWN"] == 1
        assert result["ssr_tag"] == "SSR_STATUS_UNKNOWN"
        assert D(str(sim.calls("submit_order")[0].payload["limit_price"])) > 95


def test_budget_and_refusal_preserve_positive() -> None:
    bars = Bars()
    scanner = scan.ExtremeMoverScanner(data_client=bars)
    symbols = ["ABC"] + [f"S{i}" for i in range(89)]
    rows = scanner._ssr_evidence(symbols, NOW, {"ABC": 100}, {}, False)
    assert len(bars.calls) == 9
    bars.calls.clear()
    scanner._fetch_bars_batched(symbols, NOW, scan.DataFeed.SIP)
    assert len(bars.calls) == 3
    assert rows["S1"]["ssr_status"] == "unknown"
    scanner = scan.ExtremeMoverScanner(
        data_client=bars, market_data_budgeter=scan.AlgoTraderPlusBudgeter(limit_rpm=1)
    )
    active: dict[str, Any] = {}
    rows = scanner._ssr_evidence(
        ["ABC"],
        NOW,
        {"ABC": 100},
        active,
        False,
        {"ABC": [SimpleNamespace(timestamp=OPEN, low=89)]},
    )
    assert rows["ABC"]["ssr_active"] and active["ABC"].isoformat() == "2025-12-02"


def test_reverse_without_scan_restriction(tmp_path: Path) -> None:
    from tests.test_item960_pending_entry import _dispatch, _reverse

    sim = tiers._live_sim(session="RTH", start=NOW)
    args = _reverse(tmp_path, sim)
    path = tmp_path / tiers._SCAN_MANIFEST
    doc = json.loads(path.read_text())
    doc.pop("ssr_by_symbol")
    path.write_text(json.dumps(doc))
    assert _dispatch(args) == (False, "SSR_STATUS_UNKNOWN")
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("live", [True, False])
def test_confirmed_short(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool) -> None:
    from tests import test_live_automation as automation

    shared = tmp_path / "shared"
    shared.mkdir()
    staged = automation._stage_sample_tv_preset(
        shared,
        staged_at=NOW,
        symbol="NVDA",
        side="SELL",
        session="RTH",
        trigger_price=100,
        stop_price=101.5,
        natr_pct=0.015,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_MARKET",
        limit_collar_bps=0,
        shortable=True,
        easy_to_borrow=True,
        venue_profile=tiers.LIVE_TIERED_VENUE_ID if live else None,
    )
    quote = SimpleNamespace(
        get_stock_latest_quote=lambda _: {
            "NVDA": SimpleNamespace(bid_price=100, ask_price=100.02, timestamp=NOW)
        }
    )
    alert = str(staged["alert_id"])
    if live:
        sim = tiers._live_sim(session="RTH", start=NOW)
        sim.set_price("NVDA", "100")
        sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
        live_farm, _ = tiers._live_farm(tmp_path / "live", sim)
        (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
        monkeypatch.setattr(ex.runner, "verify_live_environment", lambda: False)
        with pytest.raises(PermissionError, match="SSR_STATUS_UNKNOWN"):
            ex.submit_confirmed_tv_preset_live(
                shared,
                alert_id=alert,
                live_manifest_dir=tmp_path / "live",
                now_utc=NOW,
                farm=live_farm,
                data_client=quote,
                dry_run=True,
            )
        assert not sim.calls("submit_order")
    else:
        brokers = {k: automation._TvConfirmBroker() for k in farm.ALPACA_LANE_PROFILES}
        paper = farm.PaperFarmCoordinator(shared, alpaca_clients=brokers)
        monkeypatch.setattr(ex, "verify_paper_environment", lambda: None)
        monkeypatch.setattr(ex, "PaperFarmCoordinator", lambda _: paper)
        monkeypatch.setattr(
            scan.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=quote)
        )
        result = ex.submit_confirmed_tv_preset_paper(shared, alert_id=alert, now_utc=NOW)
        assert result["submitted"] and result["ssr_tag"] == "SSR_STATUS_UNKNOWN"
        assert result["entry_limit"] > 100
        lane = next(
            lane for lane in paper.lanes.values() if lane.counters.get("SSR_STATUS_UNKNOWN")
        )
        with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            state = db.execute(
                "SELECT reconcile_reverse_state FROM paper_entry_decisions"
            ).fetchone()
            assert state and json.loads(state[0])["ssr_tag"] == "SSR_STATUS_UNKNOWN"
        assert sum(lane.counters.get("SSR_STATUS_UNKNOWN", 0) for lane in paper.lanes.values()) == 1


def test_ibkr_unknown(tmp_path: Path) -> None:
    from tests.test_ibkr_paper_native_submitter import _du_test_account, _StubIbkrTransport

    adapter = farm.IbkrPaperAdapter(tmp_path)
    transport = _StubIbkrTransport()
    adapter.attach_native_submitter(account_id=_du_test_account(), transport=transport)
    adapter.write_status(gateway_ready=True, equity=100000, tcp_reachable=True, now_utc=NOW)
    refused = adapter.submit_guarded_entry(
        symbol="NVDA", side="SHORT", ref_price=D(100), session="RTH", now_utc=NOW
    )
    assert refused["reason"] == "SSR_NO_QUOTE" and not transport.submitted
    sent = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=D(100),
        session="RTH",
        now_utc=NOW,
        best_bid=D(100),
        best_ask=D("100.02"),
        quote_time=NOW,
    )
    assert sent["admitted"] and sent["ssr_tag"] == "SSR_STATUS_UNKNOWN"
    assert D(str(transport.submitted[0][0].price)) > 100
    assert "SSR_STATUS_UNKNOWN" in transport.submitted[0][0].tags
    replay = adapter.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=D(100),
        session="RTH",
        now_utc=NOW,
        best_bid=D(100),
        best_ask=D("100.02"),
        quote_time=NOW,
    )
    assert replay["idempotent_replay"]
    assert adapter.counters["SSR_STATUS_UNKNOWN:2025-12-01"] == 1


def test_burst_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = {
        "symbol": "ABC",
        "side": "SHORT",
        "last_price": 90,
        "easy_to_borrow": True,
        "shortable": True,
        "borrow_source": "alpaca_paper_asset",
        "best_bid": 90,
        "best_ask": 90.02,
        "latest_quote_timestamp_utc": NOW.isoformat(),
    }
    for ibkr in (True, False):
        brokers = {k: Broker() for k in farm.ALPACA_LANE_PROFILES}
        paper = farm.PaperFarmCoordinator(
            tmp_path / str(ibkr), alpaca_clients=brokers, auto_wire_ibkr_submitter=False
        )
        for lane in paper.lanes.values():
            lane.start_equity = D(100000)
        result = paper.dispatch_high_throughput(
            [row], macro_regime=-1, session="RTH", include_ibkr=ibkr, now_s=NOW.timestamp()
        )
        assert result["admitted_count"] == 1
        entry = result["admitted"][0]
        assert entry["ssr_tag"] == "SSR_STATUS_UNKNOWN"
        if ibkr:
            assert entry["limit_price"] > 90 and "SSR_STATUS_UNKNOWN" in entry["tags"]
            assert not any(b.sent for b in brokers.values())
        else:
            assert next(b.sent[0] for b in brokers.values() if b.sent).limit_price > 90
    sim = tiers._live_sim(session="RTH", start=NOW)
    live, lane = tiers._live_farm(tmp_path / "live", sim)
    # Isolate the Rule 201 decision after the independent authority gate.
    monkeypatch.setattr(farm.AlpacaPaperLane, "entry_hold_reason", lambda *a, **kw: None)
    live.dispatch_movers([row], macro_regime=-1, session="RTH", now_utc=NOW)
    assert not sim.calls("submit_order")
    assert lane.counters["ssr_short_entry_blocks"] == 1
