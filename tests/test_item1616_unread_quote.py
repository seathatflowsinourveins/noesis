"""Offline execution replay and observer transport evidence for item 1616."""

from __future__ import annotations

import importlib.util
import shutil
import socket
import subprocess
import sys
import time
import zipimport
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import patch

import pytest
import requests
from requests.adapters import HTTPAdapter
from tests import test_item799_flat_anchor_and_integrity_park as ledger
from urllib3.connection import HTTPConnection

from tier0_sota.live import paper_farm, runner, tca_parity
from tier0_sota.live.scanner import ObserverCycle

MARK = "CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE"
STAMP = ledger.BIRK_REF_TS
NOW = STAMP + timedelta(seconds=340)
FAULTS = ("timeout", "broken", 429, 500, 503, 599, 600)


def _exits(root: Path, count: int = 1) -> tuple[Any, Any]:
    root.mkdir(exist_ok=True)
    lane, broker = ledger._birk_lane(root)
    order = broker.orders["ord-birk-exit"]
    broker.fills.clear()
    for i in range(count):
        at = STAMP + timedelta(seconds=i)
        oid = f"order-{i}"
        broker.orders[oid] = SimpleNamespace(
            **(vars(order) | {"id": oid, "submitted_at": at, "filled_at": at})
        )
        broker.fills.append(ledger._fill(f"exec-{i}", oid, symbol=order.symbol, side="sell", at=at))
    return lane, broker


def _socket_get(session: requests.Session, reply: bytes, end: str) -> None:
    """Send real bytes to http.client. Closing with the GET unread produces ECONNRESET."""
    getresponse = HTTPConnection.getresponse
    client, server = socket.socketpair()
    with client, server:

        def receive(conn: Any) -> Any:
            if end != "reset":
                assert server.recv(4096).startswith(b"GET ")
            server.sendall(reply)
            if end != "stall":
                server.close()
            return getresponse(conn)

        with (
            patch.object(HTTPConnection, "_new_conn", return_value=client),
            patch.object(HTTPConnection, "getresponse", receive),
        ):
            session.get("http://127.0.0.1/data", timeout=(0.1, 0.03))


class _Data:
    def __init__(self, *answers: Any, trade: bool = False) -> None:
        self.answers = iter(answers)
        self.trade = trade
        self.calls: list[tuple[str, Any, Any, Any, Any, Any]] = []
        self._session = requests.Session()
        self._session.trust_env = False
        self.cycle = ObserverCycle(NOW, time.monotonic(), [])
        self.cycle.mount(self)

    def get_stock_quotes(self, request: Any) -> Any:
        return self._read(request, "quotes")

    def get_stock_trades(self, request: Any) -> Any:
        return self._read(request, "trades")

    def _read(self, request: Any, kind: str) -> Any:
        self.calls.append(
            (kind, request.start, request.end, request.limit, request.sort, request.feed)
        )
        answer = 200 if self.trade and kind == "quotes" else next(self.answers)
        if isinstance(answer, BaseException):
            self.cycle.failure = answer
            raise answer
        if isinstance(answer, tuple):
            _socket_get(self._session, *answer)
        elif answer in ("timeout", "broken", 600):
            code = 600 if answer == 600 else 200
            _socket_get(
                self._session,
                f"HTTP/1.1 {code} OK\r\nContent-Length: 9\r\n\r\nx".encode(),
                "stall" if answer == "timeout" else "close",
            )
        else:
            _socket_get(
                self._session,
                f"HTTP/1.1 {answer} ok\r\nConnection: close\r\nContent-Length: 0\r\n\r\n".encode(),
                "close",
            )
        if self.trade and kind == "quotes":
            return SimpleNamespace(data={})
        tick = SimpleNamespace(
            timestamp=request.end.replace(tzinfo=UTC), price=100, bid_price=99, ask_price=101
        )
        return SimpleNamespace(data={request.symbol_or_symbols: [tick]})


def _live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper_farm.AlpacaPaperLane, "environment", property(lambda _: "LIVE"))


def _wait(lane: Any, data: _Data, now: datetime = NOW, **kw: Any) -> BaseException:
    with pytest.raises(requests.RequestException) as raised:
        runner.reconcile_fills(lane, data, now_utc=now, **kw)
    assert ledger._cursor(lane.duckdb_path) is None
    assert not ledger._tca_ids(lane.duckdb_path)
    assert data.cycle.failure is raised.value
    return raised.value


@pytest.mark.parametrize("trade,live", list(product((False, True), repeat=2)))
def test_refusals_even_cut_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trade: bool, live: bool, main: Any
) -> None:
    if live:
        _live(monkeypatch)
    lane, _ = _exits(tmp_path)
    for code in (401, 403, 422):
        assert isinstance(_wait(lane, _Data(code, trade=trade)), requests.HTTPError)
        for cut, end in product(("status", "headers", "body"), ("close", "reset", "stall")):
            status = f"HTTP/1.1 {code} Refused".encode()
            reply = {
                "status": status[:10],
                "headers": status + b"\r\nContent-Len",
                "body": status + b"\r\nContent-Length: 8\r\n\r\nx",
            }[cut]
            data = _Data((reply, end), trade=trade)
            fault = _wait(lane, data)
            assert len(data.calls) == 1 + trade
            if live:
                base = _trial(
                    tmp_path / f"{code}-{cut}-{end}", main, ((reply, end),), trade, live, 340
                )
                assert (type(fault), str(fault)) == base.error
                assert data.calls == base.reads and not base.rows and base.cursor is None


@pytest.mark.parametrize("trade,live", list(product((False, True), repeat=2)))
@pytest.mark.parametrize("fault", FAULTS)
def test_fault_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trade: bool, live: bool, fault: Any
) -> None:
    if live:
        _live(monkeypatch)
    lane, _ = _exits(tmp_path)
    young = _Data(fault, trade=trade)
    before = _wait(lane, young, STAMP + timedelta(seconds=300))
    old = _Data(fault, trade=trade)
    if live or fault == 600:
        after = _wait(lane, old)
        assert (type(after), str(after)) == (type(before), str(before))
    else:
        assert runner.reconcile_fills(lane, old, now_utc=NOW) == 1
        row = ledger._tca(lane.duckdb_path)["exec-0"]
        assert row["causal_quote_status"] == MARK
        assert row["arrival_price"] is None
        assert tca_parity._is_unmeasured_tca_row(row)
        assert old.cycle.failure is None
    assert old.calls == young.calls
    assert [c[0] for c in old.calls] == (["quotes", "trades"] if trade else ["quotes"])
    for kind, start, end, limit, sort, feed in old.calls:
        assert (end - start).total_seconds() == (60 if kind == "quotes" else 300)
        assert (limit, sort.value, feed.value) == (1, "desc", "boats")


@pytest.mark.parametrize("age", [299.5, 340])
def test_one_clock_and_next_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age: float
) -> None:
    lane, broker = _exits(tmp_path, 2)
    start = STAMP + timedelta(seconds=age)
    clock = [start]

    class DateType(type):
        def __instancecheck__(cls, obj: Any) -> bool:
            return isinstance(obj, datetime)

    class Clock(datetime, metaclass=DateType):
        @classmethod
        def now(cls, tz: Any = None) -> Self:
            return cls.fromtimestamp(clock[0].timestamp(), UTC)

    original = broker.get

    def page(*args: Any) -> Any:
        clock[0] += timedelta(seconds=2)
        return original(*args)

    monkeypatch.setattr(broker, "get", page)
    monkeypatch.setattr(runner, "datetime", Clock)
    tick = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: tick[0])
    first = _Data("timeout")
    quote = first.get_stock_quotes

    def slow(request: Any) -> Any:
        try:
            return quote(request)
        finally:
            tick[0] += 0.8

    monkeypatch.setattr(first, "get_stock_quotes", slow)
    if age < 300:
        with pytest.raises(requests.Timeout):
            runner.reconcile_fills(lane, first, deadline_mono=tick[0] + 1)
        assert ledger._cursor(lane.duckdb_path) is None
    else:
        assert runner.reconcile_fills(lane, first, deadline_mono=tick[0] + 1) == 1
    clock[0] += timedelta(seconds=45)
    tick[0] += 45
    second = _Data("timeout", 200) if age < 300 else _Data(200)
    assert runner.reconcile_fills(lane, second) == (2 if age < 300 else 1)
    rows = ledger._tca(lane.duckdb_path)
    assert rows["exec-0"]["causal_quote_status"] == MARK
    assert rows["exec-1"]["arrival_price"] == Decimal(100)


def test_drain_once_and_replay(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    lane, broker = _exits(tmp_path, 5)
    faults = ["timeout", "broken", 429, 500, 599]
    for i in range(5):
        data = _Data(*faults[i:])
        assert runner.reconcile_fills(lane, data, now_utc=NOW + timedelta(seconds=i * 45)) == 1
        assert data.cycle.failure is None
        assert len(data.calls) == min(2, 5 - i)
        cursor = ledger._cursor(lane.duckdb_path)
        assert cursor and cursor[0] == f"exec-{i}"
        assert len(ledger._tca_ids(lane.duckdb_path)) == i + 1
        assert not lane.counters.get("reconcile_faults")
    broker.fills[:] = broker.fills[:1]
    assert runner.reconcile_fills(lane, _Data(503), now_utc=NOW) == 0
    assert lane.counters["reconcile_unreadable_causal_quote_fills"] == 5
    assert lane.counters["reconcile_missing_causal_quote_fills"] == 5
    assert caplog.text.count(MARK) == 5


def test_no_cached_null_for_second_execution(tmp_path: Path) -> None:
    lane, broker = _exits(tmp_path, 2)
    broker.fills[1].update(order_id="order-0", cum_qty="2")
    assert runner.reconcile_fills(lane, _Data(503), now_utc=NOW) == 1
    assert runner.reconcile_fills(lane, _Data(200), now_utc=NOW) == 1
    assert ledger._tca(lane.duckdb_path)["exec-1"]["arrival_price"] == 100


@pytest.mark.parametrize("short", ["cycle", "account"])
def test_first_handoff_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short: str) -> None:
    lane, _ = _exits(tmp_path)
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now)
    data = _Data(503, trade=True)
    if short == "cycle":
        data.cycle.deadline = now + 0.249
    _wait(lane, data, deadline_mono=now + (0.249 if short == "account" else 1))
    next_run = _Data(503, trade=True)
    quote = next_run.get_stock_quotes

    def spent(request: Any) -> Any:
        nonlocal now
        result = quote(request)
        now += 0.1
        return result

    monkeypatch.setattr(next_run, "get_stock_quotes", spent)
    assert runner.reconcile_fills(lane, next_run, now_utc=NOW, deadline_mono=now + 0.25) == 1
    assert next_run.calls == data.calls


def test_bad_time_and_preflight_wait(tmp_path: Path) -> None:
    lane, broker = _exits(tmp_path)
    tx = broker.fills[0].pop("transaction_time")
    _wait(lane, _Data(503))
    broker.fills[0]["transaction_time"] = STAMP.replace(tzinfo=None).isoformat()
    _wait(lane, _Data(503))
    broker.fills[0]["transaction_time"] = tx
    for trade in (False, True):
        data = _Data(requests.Timeout("before transport"), trade=trade)
        assert str(_wait(lane, data)) == "before transport"
    for prior in (requests.Timeout(), requests.HTTPError(response=requests.Response())):
        if prior.response is not None:
            prior.response.status_code = 403
        data = _Data(503)
        data.cycle.failure = prior
        assert _wait(lane, data) is prior
        before = lane.trading_client
        before._session = requests.Session()
        mounted = ObserverCycle(NOW, time.monotonic(), [])
        mounted.mount(before)
        mounted.failure = prior
        _wait(lane, _Data(503))
        assert mounted.failure is prior


def test_other_transport_faults_wait(tmp_path: Path) -> None:
    lane, _ = _exits(tmp_path)
    for error in (
        requests.exceptions.SSLError,
        requests.exceptions.ProxyError,
        requests.exceptions.RetryError,
        requests.exceptions.InvalidURL,
    ):
        failure = error()
        failure.__cause__ = ConnectionRefusedError()
        with patch.object(HTTPAdapter, "send", side_effect=failure):
            assert isinstance(_wait(lane, _Data(200)), error)
    for refusal in (401, 403, 422, 600):
        response = requests.Response()
        response.status_code = refusal
        failed = requests.ConnectTimeout()
        failed.__cause__ = requests.HTTPError(response=response)
        with patch.object(HTTPAdapter, "send", side_effect=failed):
            assert _wait(lane, _Data(200)) is failed
    for end in ("stall", "reset"):
        _wait(lane, _Data((b"", end)))


def test_confirmed_disconnect_and_connect_timeout(tmp_path: Path) -> None:
    for trade in (False, True):
        lane, _ = _exits(tmp_path / str(trade))
        data = _Data((b"", "close"), trade=trade)
        assert runner.reconcile_fills(lane, data, now_utc=NOW) == 1
    lane, _ = _exits(tmp_path / "connect")
    with patch.object(HTTPAdapter, "send", side_effect=requests.ConnectTimeout()):
        assert runner.reconcile_fills(lane, _Data(200), now_utc=NOW) == 1


def test_orders_and_bad_prices_still_fail(tmp_path: Path) -> None:
    lane, broker = _exits(tmp_path)
    lookup = broker.get_order_by_id
    for target in ("order-0", ledger.ENTRY_UUID):

        def fetch(oid: str, *args: Any, target: str = target) -> Any:
            if oid == target:
                raise requests.Timeout("order")
            return lookup(oid, *args)

        with patch.object(broker, "get_order_by_id", fetch), pytest.raises(requests.Timeout):
            runner.reconcile_fills(lane, _Data(503), now_utc=NOW)
    with (
        patch.object(broker, "get", side_effect=requests.Timeout()),
        pytest.raises(requests.Timeout),
    ):
        runner.reconcile_fills(lane, _Data(503), now_utc=NOW)
    broker.fills[0]["price"] = "-1"
    with pytest.raises(ValueError):
        runner.reconcile_fills(lane, _Data(503), now_utc=NOW)
    assert ledger._cursor(lane.duckdb_path) is None
    assert not ledger._tca_ids(lane.duckdb_path)


@pytest.fixture(scope="module")
def main(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Load only the three affected modules from the pinned local main tree."""
    archive = tmp_path_factory.mktemp("baseline") / "main.zip"
    git = shutil.which("git")
    assert git
    subprocess.run(
        [
            git,
            "archive",
            "--format=zip",
            f"--output={archive}",
            "121cdb30fdc742bfe6471451bf17fce501fdb38c:src/tier0_sota/live",
            "paper_farm.py",
            "scanner.py",
            "runner.py",
        ],
        check=True,
    )
    loader = zipimport.zipimporter(str(archive))
    modules = SimpleNamespace()
    with patch.dict(sys.modules):
        for name in ("paper_farm", "scanner", "runner"):
            key = f"tier0_sota.live.{name}"
            spec = loader.find_spec(key)
            assert spec
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            loader.exec_module(mod)
            setattr(modules, name, mod)
    return modules


def _trial(
    root: Path, code: Any, answers: tuple[Any, ...], trade: bool, live: bool, age: float
) -> Any:
    env = "LIVE" if live else "PAPER"
    with (
        patch.object(ledger, "paper_farm", code.paper_farm),
        patch.object(code.paper_farm.AlpacaPaperLane, "environment", property(lambda _: env)),
        patch.object(sys.modules[__name__], "ObserverCycle", code.scanner.ObserverCycle),
    ):
        lane, broker = _exits(root, len(answers))
        data = _Data(*answers, trade=trade)
        error = None
        try:
            code.runner.reconcile_fills(lane, data, now_utc=STAMP + timedelta(seconds=age))
        except requests.RequestException as exc:
            assert data.cycle.failure is exc
            error = (type(exc), str(exc))
        rows = ledger._whole_table(lane.duckdb_path, "paper_tca_fills")
        cursor = ledger._cursor(lane.duckdb_path)
        return SimpleNamespace(
            rows=rows,
            cursor=cursor and cursor[0],
            error=error,
            reads=data.calls,
            broker=broker.calls,
            marked=data.cycle.failure is not None,
        )


@pytest.mark.parametrize("trade,live", list(product((False, True), repeat=2)))
def test_only_book_where_main_stops(tmp_path: Path, main: Any, trade: bool, live: bool) -> None:
    from tier0_sota.live import scanner

    head = SimpleNamespace(runner=runner, scanner=scanner, paper_farm=paper_farm)
    cases: list[tuple[float, tuple[Any, ...]]] = [
        (340, (fault,)) for fault in (*FAULTS, 401, 403, 422, 200)
    ]
    cases += [(299.5, ("timeout",)), (340, (200, "timeout")), (340, (200, 503))]
    priced = _trial(tmp_path / "priced", main, (200,), trade, live, 340).rows[0]
    if live:
        cases += [(340, ("timeout", 200)), (340, (503,) * 5)]
    for i, (age, answers) in enumerate(cases):
        base = _trial(tmp_path / f"base-{i}", main, answers, trade, live, age)
        new = _trial(tmp_path / f"new-{i}", head, answers, trade, live, age)
        assert new.reads == base.reads
        if new.rows and new.rows[0]["causal_quote_status"] == MARK:
            assert not live and age > 300 and answers[0] in FAULTS[:-1]
            assert base.error and base.marked and not base.rows and base.cursor is None
            assert new.cursor == "exec-0" and not new.error and not new.marked
            assert new.broker == [*base.broker, ("get_account", "")]
            expected = dict.fromkeys(ledger._QUOTE_DEPENDENT_COLUMNS) | {
                "causal_quote_status": MARK
            }
            assert new.rows == [priced | expected]
        elif not live and answers == (200, 503):
            assert base.error and not new.error and not new.marked
            assert new.rows == base.rows and new.cursor == base.cursor == "exec-0"
        else:
            assert new == base
