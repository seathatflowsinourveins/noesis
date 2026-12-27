"""Offline execution replay and observer transport evidence for item 1616."""

from __future__ import annotations

import importlib.util
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import zipimport
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.client import RemoteDisconnected
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import Mock, patch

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
FAULTS = ("silence", "status-stall", "timeout", "broken", 429, 500, 503, 599, 600)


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
    """Send real bytes to http.client, distinguishing an abortive TCP close from EOF."""
    getresponse = HTTPConnection.getresponse
    if end == "reset":
        # An unread socketpair can produce plain EOF on macOS. Force a real TCP RST.
        with socket.create_server(("127.0.0.1", 0)) as listener:
            client = socket.create_connection(listener.getsockname(), timeout=1)
            server, _ = listener.accept()
    else:
        client, server = socket.socketpair()
    with client, server:

        def receive(conn: Any) -> Any:
            assert server.recv(4096).startswith(b"GET ")
            if end == "reset":
                server.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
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
        elif answer in ("silence", "status-stall"):
            reply = b"" if answer == "silence" else b"HTTP/1.1 403 Forbidden"
            _socket_get(self._session, reply, "stall")
        elif answer in ("refused", "connect-timeout"):
            with socket.socket() as listener, socket.socket() as filler:
                listener.bind(("127.0.0.1", 0))
                address = listener.getsockname()
                if answer == "connect-timeout":
                    # Fill the accept queue. Darwin treats a zero backlog as the default.
                    listener.listen(1 if sys.platform == "darwin" else 0)
                    filler.settimeout(1)
                    filler.connect(address)
                elif sys.platform == "darwin":
                    # A bound, non-listening port times out here instead of refusing.
                    listener.close()
                self._session.get(f"http://127.0.0.1:{address[1]}/", timeout=0.04)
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
        line = f"HTTP/1.1 {code} Refused\r\n".encode()
        _wait(lane, _Data((line, "stall"), trade=trade))
        for cut, end in product(("status", "headers", "body"), ("close", "reset", "stall")):
            reply = {
                "status": line[:10],
                "headers": line + b"Content-Len",
                "body": line + b"Content-Length: 8\r\n\r\nx",
            }[cut]
            data = _Data((reply, end), trade=trade)
            if not live and cut == "status" and end == "stall":
                partial, _ = _exits(tmp_path / f"partial-{code}")
                assert runner.reconcile_fills(partial, data, now_utc=NOW) == 1
                assert ledger._tca(partial.duckdb_path)["exec-0"]["causal_quote_status"] == MARK
                continue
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
    if fault in ("silence", "status-stall"):
        assert isinstance(before.__cause__, requests.ReadTimeout)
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
    first = _Data("silence")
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
    second = _Data("silence", 200) if age < 300 else _Data(200)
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
        if i + 1 < len(faults):
            outcome = runner.last_reconcile_outcome(lane)
            assert outcome and outcome["backlog_remaining"] and not outcome["error"]
            assert "unreadable" in outcome["stop_reason"]
            assert f"order_id=order-{i + 1}" in outcome["stop_reason"]
        assert len(ledger._tca_ids(lane.duckdb_path)) == i + 1
        assert not lane.counters.get("reconcile_faults")
    broker.fills[:] = broker.fills[:1]
    assert runner.reconcile_fills(lane, _Data(503), now_utc=NOW) == 0
    assert lane.counters["reconcile_unreadable_causal_quote_fills"] == 5
    assert lane.counters["reconcile_missing_causal_quote_fills"] == 5
    assert caplog.text.count(MARK) == 5


def _partials(root: Path, count: int) -> tuple[Any, Any]:
    lane, broker = _exits(root, count)
    for i, fill in enumerate(broker.fills):
        fill.update(order_id="order-0", cum_qty=str(i + 1))
    return lane, broker


@pytest.mark.parametrize("age,booked", [(340, 20), (318.5, 19)])
def test_one_answer_per_order(
    tmp_path: Path, main: Any, caplog: pytest.LogCaptureFixture, age: float, booked: int
) -> None:
    base = _trial(tmp_path / "base", main, ("silence",), False, False, age, partials=20)
    assert base.error and base.marked and not base.rows and base.cursor is None
    priced = _trial(tmp_path / "priced", main, (200,), False, False, age, partials=20)
    lane, _ = _partials(tmp_path, 20)
    now = STAMP + timedelta(seconds=age)
    data = _Data("silence")
    assert runner.reconcile_fills(lane, data, now_utc=now) == booked
    assert len(data.calls) == 1 and data.calls == base.reads == priced.reads
    cursor = ledger._cursor(lane.duckdb_path)
    assert cursor and cursor[0] == f"exec-{booked - 1}"
    assert lane.counters["reconcile_unreadable_causal_quote_fills"] == booked
    assert lane.counters["reconcile_missing_causal_quote_fills"] == booked
    assert caplog.text.count(MARK) == booked
    if booked == 19:
        assert runner.reconcile_fills(lane, _Data(200), now_utc=now + timedelta(seconds=45)) == 1
    missing = dict.fromkeys(ledger._QUOTE_DEPENDENT_COLUMNS) | {"causal_quote_status": MARK}
    assert ledger._whole_table(lane.duckdb_path, "paper_tca_fills") == [
        row if booked == 19 and row["execution_id"] == "exec-19" else row | missing
        for row in priced.rows
    ]


def test_interleaved_partial_reuses_only_its_order(tmp_path: Path) -> None:
    lane, broker = _exits(tmp_path, 3)
    broker.fills[2].update(order_id="order-0", cum_qty="2")
    data = _Data("silence", 200)
    assert runner.reconcile_fills(lane, data, now_utc=NOW) == 3
    assert len(data.calls) == 2
    rows = ledger._tca(lane.duckdb_path)
    assert rows["exec-0"]["causal_quote_status"] == rows["exec-2"]["causal_quote_status"] == MARK
    assert rows["exec-1"]["arrival_price"] == 100


def test_younger_partial_waits_for_new_quote(tmp_path: Path) -> None:
    lane, broker = _partials(tmp_path, 2)
    broker.fills[1]["transaction_time"] = (STAMP + timedelta(seconds=20)).isoformat()
    now = STAMP + timedelta(seconds=310)
    assert runner.reconcile_fills(lane, _Data(503), now_utc=now) == 1
    assert runner.reconcile_fills(lane, _Data(200), now_utc=now + timedelta(seconds=45)) == 1
    assert ledger._tca(lane.duckdb_path)["exec-1"]["arrival_price"] == 100

    # A native stop's quote is benchmarked at the final fill, 230 s after exec-0.
    lane, broker = _partials(tmp_path / "native", 2)
    stop = broker.orders["order-0"]
    stop.client_order_id = f"stop-{ledger.ENTRY_UUID}-deadbeef"
    stop.stop_price = Decimal("49.25")
    final = STAMP + timedelta(seconds=230)
    broker.fills[1]["transaction_time"] = final.isoformat()
    stop.filled_at = final
    _wait(lane, _Data("silence"), NOW)  # exec-0 is 340 s old, the reference only 110 s.
    _wait(lane, _Data(503), final + timedelta(seconds=300))
    stop.filled_at = final.replace(tzinfo=None)
    _wait(lane, _Data(503), final + timedelta(seconds=301))
    stop.filled_at = final
    _wait(lane, _Data(503), NOW, causal_quote_grace_secs=110)
    assert runner.reconcile_fills(lane, _Data(503), now_utc=NOW, causal_quote_grace_secs=109) == 2


def test_replayed_partial_does_not_count_twice(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    lane, broker = _partials(tmp_path, 2)
    broker.fills.insert(1, dict(broker.fills[0]))
    assert runner.reconcile_fills(lane, _Data(503), now_utc=NOW) == 2
    assert lane.counters["reconcile_missing_causal_quote_fills"] == 2
    assert lane.counters["reconcile_unreadable_causal_quote_fills"] == 2
    assert caplog.text.count(MARK) == 2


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
    _wait(lane, _Data(503), causal_quote_grace_secs=340)
    partials, partial_broker = _partials(tmp_path / "custom-grace", 2)
    partial_broker.fills[1]["transaction_time"] = (STAMP + timedelta(seconds=20)).isoformat()
    assert (
        runner.reconcile_fills(partials, _Data(503), now_utc=NOW, causal_quote_grace_secs=320) == 1
    )
    assert ledger._tca_ids(partials.duckdb_path) == ["exec-0"]
    outcome = runner.last_reconcile_outcome(partials)
    assert outcome and "grace" in outcome["stop_reason"]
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

    class ReadTimeout(requests.Timeout):
        pass

    with patch.object(HTTPAdapter, "send", side_effect=ReadTimeout()):
        assert isinstance(_wait(lane, _Data(200)), ReadTimeout)
    for error in (
        requests.exceptions.SSLError,
        requests.exceptions.ProxyError,
        requests.exceptions.RetryError,
        requests.exceptions.InvalidURL,
    ):
        failure = error()
        failure.__cause__ = RemoteDisconnected("closed")
        with patch.object(HTTPAdapter, "send", side_effect=failure):
            assert isinstance(_wait(lane, _Data(200)), error)
    for refusal in (401, 403, 422, 600):
        response = requests.Response()
        response.status_code = refusal
        failed = requests.ReadTimeout()
        failed.__cause__ = requests.HTTPError(response=response)
        with patch.object(HTTPAdapter, "send", side_effect=failed):
            assert _wait(lane, _Data(200)) is failed
    _wait(lane, _Data((b"", "reset")))


def test_status_before_headers(tmp_path: Path) -> None:
    lane, _ = _exits(tmp_path / "invalid-status")
    for status in ("503", 503.0, True):
        response = requests.Response()
        response.raw = Mock()
        response.raw.stream.side_effect = requests.ReadTimeout()
        with (
            patch.object(response, "status_code", status),
            patch.object(HTTPAdapter, "send", return_value=response),
        ):
            _wait(lane, _Data(200))
    for code in (200, 429, 503, 600):
        lane, _ = _exits(tmp_path / str(code))
        data = _Data((f"HTTP/1.1 {code} test\r\n".encode(), "stall"))
        if code == 600:
            _wait(lane, data)
        else:
            assert runner.reconcile_fills(lane, data, now_utc=NOW) == 1
            assert ledger._tca(lane.duckdb_path)["exec-0"]["causal_quote_status"] == MARK


def test_confirmed_disconnect(tmp_path: Path) -> None:
    for trade in (False, True):
        lane, _ = _exits(tmp_path / str(trade))
        data = _Data((b"", "close"), trade=trade)
        assert runner.reconcile_fills(lane, data, now_utc=NOW) == 1


@pytest.mark.parametrize("trade", [False, True])
def test_connect_failures_wait(tmp_path: Path, trade: bool) -> None:
    lane, _ = _exits(tmp_path)
    for fault, expected in (
        ("refused", ConnectionRefusedError),
        ("connect-timeout", requests.ConnectTimeout),
    ):
        error: BaseException | None = _wait(lane, _Data(fault, trade=trade))
        while error and not isinstance(error, expected):
            error = error.__cause__ or error.__context__
        assert isinstance(error, expected)


def test_orders_and_bad_prices_still_fail(tmp_path: Path) -> None:
    progress, _ = _exits(tmp_path / "progress", 2)
    data = _Data(200, requests.Timeout("before transport"))
    assert runner.reconcile_fills(progress, data, now_utc=NOW) == 1
    outcome = runner.last_reconcile_outcome(progress)
    assert outcome and outcome["reconcile_deferred_by_deadline"]
    assert "before transport" not in outcome.get("stop_reason", "")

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
            "f0a9119e0bb855c49d6fb9ffe502c548c233d900:src/tier0_sota/live",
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
    root: Path,
    code: Any,
    answers: tuple[Any, ...],
    trade: bool,
    live: bool,
    age: float,
    *,
    partials: int = 0,
) -> Any:
    env = "LIVE" if live else "PAPER"
    with (
        patch.object(ledger, "paper_farm", code.paper_farm),
        patch.object(code.paper_farm.AlpacaPaperLane, "environment", property(lambda _: env)),
        patch.object(sys.modules[__name__], "ObserverCycle", code.scanner.ObserverCycle),
    ):
        lane, broker = _partials(root, partials) if partials else _exits(root, len(answers))
        data = _Data(*answers, trade=trade)
        error = None
        try:
            code.runner.reconcile_fills(lane, data, now_utc=STAMP + timedelta(seconds=age))
        except requests.RequestException as exc:
            assert data.cycle.failure is exc
            # Connection attempts bind fresh ephemeral loopback ports in each trial.
            error = (type(exc), re.sub(r"port=\d+", "port=<bound>", str(exc)))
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
    cases += [
        (299.5, ("silence",)),
        (340, ("refused",)),
        (340, ("connect-timeout",)),
        (340, (200, "timeout")),
        (340, (200, 503)),
    ]
    priced = _trial(tmp_path / "priced", main, (200,), trade, live, 340).rows[0]
    if live:
        cases += [(340, ("timeout", 200)), (340, (503,) * 5)]
    for i, (age, answers) in enumerate(cases):
        base = _trial(tmp_path / f"base-{i}", main, answers, trade, live, age)
        new = _trial(tmp_path / f"new-{i}", head, answers, trade, live, age)
        assert new.reads == base.reads
        if not live and age > 300 and answers[0] in FAULTS[:-1]:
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
