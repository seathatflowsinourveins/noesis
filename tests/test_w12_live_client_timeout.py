"""W12. Every Alpaca REST call of live and paper supervision ends."""

from __future__ import annotations

import socket
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import requests
from alpaca.common.enums import BaseURL
from alpaca.common.exceptions import APIError
from requests.adapters import HTTPAdapter
from tests import test_item835_exit_ladder_reads as ladder
from tests import test_live_tiers as tiers
from tests.test_live_tiers import _FAKE_KEY_VALUE, _FAKE_LIVE_KEY_ID, _FAKE_PAPER_KEY_ID

from tier0_sota.live import execution, scanner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_URL = "https://example.invalid"


def _build() -> pf.AlpacaLiveClients:
    return pf.build_alpaca_live_clients(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE)


def _assert_bounded(timeout: Any) -> None:
    connect, read = timeout
    assert 0 < connect <= 3.0 and 0 < read <= 7.0 and connect + read <= 10.0


def test_build_alpaca_live_clients_disables_retries_and_binds_timeout() -> None:
    # Patched before the build, so the wrapper captures the fake transport.
    with patch.object(requests.Session, "request", autospec=True) as sent:
        clients = _build()
        for client in (clients.trading, clients.data):
            assert client._retry == 0
            assert "request" in vars(client._session)  # the wrapper shadows the class method
            client._session.request("GET", _URL)
            _assert_bounded(sent.call_args.kwargs["timeout"])
            for raw, expected in (
                (None, (3.0, 7.0)),
                (60.0, (3.0, 7.0)),
                ((20.0, 30.0), (3.0, 7.0)),
                (0.5, (0.5, 0.5)),
                ((1.0, 2.0), (1.0, 2.0)),
                ((5.0, 2.0), (3.0, 2.0)),
            ):
                client._session.request("GET", _URL, timeout=raw)
                assert sent.call_args.kwargs["timeout"] == expected
            wires = sent.call_count
            for bad in (
                0,
                -1.0,
                True,
                float("nan"),
                float("inf"),
                "5",
                (1.0, 0.0),
                (1.0, float("inf")),
                (False, 2.0),
            ):
                with pytest.raises(ValueError, match="HTTP timeout must be"):
                    client._session.request("GET", _URL, timeout=bad)
            assert sent.call_count == wires  # a refused timeout never reaches the wire

    bare = SimpleNamespace(
        _session=SimpleNamespace(request=lambda method, url, **kwargs: kwargs["timeout"])
    )
    with patch.object(pf.ad, "StockHistoricalDataClient", return_value=bare):
        data = _build().data
    assert data is bare and not hasattr(data, "_retry")
    assert data._session.request("GET", _URL) == (3.0, 7.0)


@pytest.mark.parametrize(
    "broken",
    [{}, {"_session": SimpleNamespace(request=None)}],
    ids=["no-session", "request-not-callable"],
)
@pytest.mark.parametrize("target", ["trading", "data"])
def test_build_alpaca_live_clients_fails_closed_without_session_request(
    target: str, broken: dict[str, Any]
) -> None:
    fake = SimpleNamespace(
        _sandbox=False, _base_url=BaseURL.TRADING_LIVE, _api_key=_FAKE_LIVE_KEY_ID, **broken
    )
    module, attr, name = {
        "trading": (pf.at, "TradingClient", "live trading client"),
        "data": (pf.ad, "StockHistoricalDataClient", "live market-data client"),
    }[target]
    with (
        patch.object(module, attr, return_value=fake),
        pytest.raises(RuntimeError, match=f"{name} exposes no HTTP session"),
    ):
        _build()


def test_live_clients_stalled_request_fails_closed_without_retry_fake_session() -> None:
    gateway_timeout = requests.Response()
    gateway_timeout.status_code = 504
    gateway_timeout._content = b'{"code": 1, "message": "offline gateway timeout"}'
    cases: tuple[tuple[dict[str, Any], type[Exception]], ...] = (
        (
            {"side_effect": requests.exceptions.ReadTimeout("stalled")},
            requests.exceptions.ReadTimeout,
        ),
        ({"return_value": gateway_timeout}, APIError),
    )
    for transport, error in cases:
        with (
            patch.object(requests.Session, "request", autospec=True, **transport) as sent,
            patch("alpaca.common.rest.time.sleep") as mock_sleep,
        ):
            clients = _build()
            for call in (
                clients.trading.get_clock,
                lambda data=clients.data: data._request("GET", "/stocks/quotes/latest"),
            ):
                sent.reset_mock()
                with pytest.raises(error):
                    call()
                assert sent.call_count == 1
                _assert_bounded(sent.call_args.kwargs["timeout"])
            mock_sleep.assert_not_called()


def test_live_clients_silent_loopback_server_times_out_within_10s() -> None:
    """A server that accepts and never answers: one connection, then a bounded failure."""
    stop = threading.Event()
    accepted: list[socket.socket] = []
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    def hold_connections() -> None:
        while not stop.is_set():
            try:
                accepted.append(server.accept()[0])
            except TimeoutError:
                continue
            except OSError:
                return

    acceptor = threading.Thread(target=hold_connections, daemon=True)
    try:
        try:
            server.bind(("127.0.0.1", 0))
        except PermissionError as exc:
            pytest.skip(f"sandbox denied loopback bind: {exc}")
        server.listen(5)
        server.settimeout(0.1)
        acceptor.start()
        clients = _build()
        # Redirected only after the build, so the live-endpoint assertion stays intact.
        clients.trading._base_url = f"http://127.0.0.1:{server.getsockname()[1]}"
        clients.trading._session.trust_env = False  # no host proxy between test and server
        started = time.monotonic()
        with pytest.raises((requests.exceptions.Timeout, TimeoutError)):
            clients.trading.get_clock()
        elapsed = time.monotonic() - started
        assert elapsed <= 10.0
        assert len(accepted) == 1  # no automatic retry
    finally:
        stop.set()
        if acceptor.ident is not None:
            acceptor.join(timeout=2.0)
        for conn in accepted:
            conn.close()
        server.close()


@pytest.fixture
def paper_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        scanner, "resolve_alpaca_env_creds", lambda *_: (_FAKE_PAPER_KEY_ID, _FAKE_KEY_VALUE)
    )


@pytest.mark.usefixtures("paper_credentials")
def test_paper_supervision_never_waits_forever_for_an_answer(tmp_path: Path) -> None:
    """``run_execution`` keeps these clients for days, and systemd only restarts ended programs."""
    with patch.object(
        requests.Session,
        "request",
        autospec=True,
        side_effect=requests.exceptions.ReadTimeout("stalled"),
    ) as sent:
        farm = pf.PaperFarmCoordinator(tmp_path)
        data = scanner.ExtremeMoverScanner.from_env().data_client
        assert data is not None
        calls = {name: lane.trading_client.get_clock for name, lane in farm.lanes.items()}
        assert set(calls) == set(pf.ALPACA_LANE_PROFILES)
        calls["data"] = lambda: data._request("GET", "/stocks/quotes/latest")
        for name, call in calls.items():
            sent.reset_mock()
            with pytest.raises(requests.exceptions.ReadTimeout):
                call()
            assert sent.call_count == 1, name
            _assert_bounded(sent.call_args.kwargs["timeout"])


@pytest.mark.usefixtures("paper_credentials")
@pytest.mark.parametrize("remaining", [0.4, 6.0, 90.0])
def test_the_observer_keeps_its_own_tighter_limits(remaining: float) -> None:
    cycle = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    data = scanner.ExtremeMoverScanner.from_env(observer=cycle).data_client
    assert data is not None
    with (
        patch.object(cycle, "remaining", return_value=remaining),
        patch.object(
            HTTPAdapter, "send", autospec=True, side_effect=requests.exceptions.ReadTimeout
        ) as sent,
        pytest.raises(requests.exceptions.ReadTimeout),
    ):
        data._request("GET", "/stocks/quotes/latest")
    connect = min(2.0, remaining / 4)
    assert sent.call_args.args[3] == (connect, min(5.0, remaining - connect))


@pytest.mark.parametrize(("priority", "rest_secs"), [(85.0, 4), (10.0, 60)])
@pytest.mark.parametrize("lost", ["submit", "first read", "second read"])
def test_a_lost_answer_does_not_let_an_entry_rest_longer(
    tmp_path: Path, lost: str, priority: float, rest_secs: int
) -> None:
    """The limit ends the wait for the answer, but the order already rests at the broker.

    The program rebuilds its guards before ``watch``, so the limit has to survive that too.
    """
    no_answer = requests.exceptions.ReadTimeout("no answer")
    sims = ladder._resting_sims()
    scan, symbol, _side = tiers._scan_with_one_mover("PRE_MARKET", "LONG")
    scan["entries"][0]["potential_priority_score"] = priority
    seen: dict[str, Any] = {}

    def lose_second_read(sim: Any) -> None:
        answer = sim.get_order_by_id

        def first(*args: Any, **kwargs: Any) -> Any:
            order = answer(*args, **kwargs)
            sim.get_order_by_id = answer
            sim.fail_next("get_order_by_id", no_answer)
            return order

        sim.get_order_by_id = first

    def enter(ctx: SimpleNamespace) -> None:
        for sim in sims.values():
            sim.set_price(symbol, "100.01")
            if lost == "submit":
                sim.fail_next("submit_order", no_answer, applied=True)
            elif lost == "first read":
                sim.fail_next("get_order_by_id", no_answer)
            else:
                lose_second_read(sim)
        ctx.sip.deliver(symbol, "100.01", datetime.now(UTC))

    def watch(ctx: SimpleNamespace) -> None:
        guard = ctx.guards[symbol]
        sim = sims[guard.lane.account]
        seen["unresolved"] = guard.pending_entry_qty is not None
        placed = sim.inspect_order(guard.parent.id).created_at
        for age in (rest_secs - 1, rest_secs):
            execution.ensure_native_protective_stops(
                ctx.farm,
                ctx.guards,
                session="PRE_MARKET",
                now_utc=placed + timedelta(seconds=age),
            )
            seen[f"cancels after {age} s"] = len(sim.calls("cancel_order_by_id"))

    tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="PRE_MARKET",
        ticks=4,
        script={2: enter, 4: watch},
        scan_doc=scan,
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )
    assert seen == {
        "unresolved": True,
        f"cancels after {rest_secs - 1} s": 0,
        f"cancels after {rest_secs} s": 1,
    }
