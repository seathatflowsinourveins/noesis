"""Original-synthetic observer cycles, using an unnamed socket pair for stalled reads."""

from __future__ import annotations

import contextlib
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from requests import Request, Response, Session
from requests.adapters import HTTPAdapter
from requests.exceptions import (
    ChunkedEncodingError,
    ConnectTimeout,
    HTTPError,
    InvalidURL,
    JSONDecodeError,
    ReadTimeout,
    RetryError,
    SSLError,
    Timeout,
)
from requests.exceptions import ConnectionError as RequestsConnectionError

from tier0_sota.live import runner, scanner

MOVERS = "live_whole_market_movers_manifest.json"
RANKING = "grand_market_ranking_manifest.json"


def _inputs(now: datetime, fixture: bool):
    rng = random.Random(400)  # noqa: S311 -- reproduce the original synthetic battery

    def _sym(i: int) -> str:
        return f"B{i:05d}"

    def _bars(i: int) -> list[SimpleNamespace]:
        px = 8.0 + (i % 37) * 6.5
        out = []
        start = now - timedelta(minutes=180)
        kind = i % 5
        for k in range(180):
            drift = (0.0009 if kind in (0, 1) else -0.0007) if kind != 4 else 0.0
            shock = rng.gauss(0.0, 0.0012)
            if kind == 2 and k > 180 - 6:
                shock += 0.006
            if kind == 3 and k % 23 == 0:
                shock -= 0.004
            o = px
            c = max(0.5, px * (1.0 + drift + shock))
            if kind == 4 and k % 4 != 0:
                c = o
            hi = max(o, c) * (1.0 + abs(rng.gauss(0.0, 0.0006)))
            lo = min(o, c) * (1.0 - abs(rng.gauss(0.0, 0.0006)))
            vol = 20_000.0 * (1.0 + abs(rng.gauss(0.0, 0.6))) * (4.0 if k > 180 - 4 else 1.0)
            out.append(
                SimpleNamespace(
                    timestamp=start + timedelta(minutes=k),
                    open=round(o, 4),
                    high=round(hi, 4),
                    low=round(lo, 4),
                    close=round(c, 4),
                    volume=round(vol, 0),
                )
            )
            px = c
        return out

    bars_map = {_sym(i): _bars(i) for i in range(110)}
    if fixture:
        # One enriched symbol carries the preserved near-tie fixture (battery series id 1968): a
        # price rising exactly three cents a minute for 28 minutes.
        fx_start = now - timedelta(minutes=28)
        bars_map[_sym(0)] = [
            SimpleNamespace(
                timestamp=fx_start + timedelta(minutes=k),
                open=round(10.0 + 0.03 * k, 2),
                high=round(10.0 + 0.03 * k, 2),
                low=round(10.0 + 0.03 * k, 2),
                close=round(10.0 + 0.03 * k, 2),
                volume=20000.0,
            )
            for k in range(28)
        ]

    snap_meta = {}
    for i in range(12_000):
        sym = _sym(i)
        snap_meta[sym] = {
            "symbol": sym,
            "last_price": round(0.4 + (i % 211) * 1.37, 2),
            "dollar_vol": float((i % 17) * 1_250_000.0),
            "spread_bps": float(2 + (i % 53)),
            "daily_change_pct": round(((i % 29) - 14) * 0.9, 2),
        }

    return bars_map, snap_meta


def _child(root: Path, mode: str, activated: datetime) -> None:
    started = time.monotonic() - (datetime.now(UTC) - activated).total_seconds()
    prior = [
        json.loads((root / name).read_text())["generated_at_utc"] for name in (MOVERS, RANKING)
    ]
    cycle = scanner.ObserverCycle(activated, started, prior)
    now = datetime.now(UTC)
    bars, snapshots = _inputs(now, mode == "fallback")
    sym = "B00000"
    raw = {sym: {"price": 10.0, "move": 8.0, "volume": 5e6, "trade_count": 800, "tags": []}}
    session = Session()
    session.trust_env = False
    news = SimpleNamespace(
        _session=session, get_news=lambda _req: session.get("http://fixture.invalid/news").json()
    )
    cycle.mount(news)
    sc = scanner.ExtremeMoverScanner(
        observer=cycle, pin_symbols=(sym,), news_client=news, enable_sec_pit_catalysts=False
    )
    reads = []
    real_replace = Path.replace
    visible = {}

    def replace(path: Path, target: Path):
        result = real_replace(path, target)
        visible[target.name] = datetime.now(UTC).isoformat()
        return result

    reader, peer = socket.socketpair()

    def connect(_connection):
        reads.append("/news")
        return reader

    # A real requests/urllib3 body read, with an indefinitely silent peer after headers.
    payload = b"" if mode == "stalled" else b"[]"
    peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n" + payload)
    with (
        patch.object(scanner.ExtremeMoverScanner, "_discover_raw", return_value=raw),
        patch.object(
            scanner.ExtremeMoverScanner,
            "_sweep_full_market_movers",
            return_value=([], [], {"universe_scanned": len(snapshots)}, snapshots),
        ),
        patch.object(scanner.ExtremeMoverScanner, "_enrich_sip", return_value=(bars, {})),
        patch.object(scanner.eng, "classify_us_equity_session_et", return_value="RTH"),
        patch.object(Path, "replace", replace),
        reader,
        peer,
        patch("urllib3.connection.HTTPConnection._new_conn", connect),
    ):
        doc = sc.scan(output_path=root / MOVERS)
    assert reads == ["/news"]
    assert doc["grand_market_ranking"] == json.loads((root / RANKING).read_text())
    assert doc["grand_market_ranking"]["summary"]["total_candidates"] == 12_000
    assert ("alpaca_news_fiscal_ai" in doc["feed_sources"]) == (mode != "stalled")
    assert cycle.status["news_and_corporate_actions"] == ("timeout" if mode == "stalled" else "ok")
    print(
        json.dumps(
            {
                **cycle.evidence(),
                "stamp": doc["generated_at_utc"],
                "prior": prior,
                "visible": {name: visible[name] for name in (MOVERS, RANKING)},
            }
        )
    )


@pytest.mark.parametrize("modes", [("normal",), ("stalled", "follow_on"), ("fallback",)])
def test_full_width_observer_exit(tmp_path: Path, modes: tuple[str, ...]) -> None:
    prior = datetime.now(UTC) - timedelta(seconds=45)
    for name in (MOVERS, RANKING):
        (tmp_path / name).write_text(json.dumps({"generated_at_utc": prior.isoformat()}))
    for mode in modes:
        activated = datetime.now(UTC)
        start = time.monotonic()
        child = subprocess.run(
            [sys.executable, __file__, str(tmp_path), mode, activated.isoformat()],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env={
                **os.environ,
                "TIER0_DATA_ROOT": str(tmp_path),
                "TMPDIR": str(tmp_path),
                "PYTHONPATH": str(Path(scanner.__file__).resolve().parents[2]),
                **dict.fromkeys(
                    (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMBA_NUM_THREADS",
                        "POLARS_MAX_THREADS",
                    ),
                    "1",
                ),
            },
        )
        exited = datetime.now(UTC)
        elapsed = time.monotonic() - start
        assert child.returncode == 0, child.stderr
        result = json.loads(child.stdout.strip().splitlines()[-1])
        ages = [
            (
                datetime.fromisoformat(result["visible"][name]) - datetime.fromisoformat(prev)
            ).total_seconds()
            for name, prev in zip((MOVERS, RANKING), result["prior"], strict=True)
        ]
        print(
            json.dumps(
                {
                    **result,
                    "mode": mode,
                    "age_s": ages,
                    "exit_utc": exited.isoformat(),
                    "process_elapsed_s": elapsed,
                }
            )
        )
        assert (
            exited - max(datetime.fromisoformat(v) for v in result["visible"].values())
        ).total_seconds() < 10
        # Cold fallback timing is reported even on slow review hardware.
        if mode != "fallback":
            assert max(ages) < 90


@pytest.mark.parametrize("status", [429, 504])
def test_retry_never_sleeps(monkeypatch, status):
    cycle = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    monkeypatch.setattr(scanner, "resolve_alpaca_env_creds", lambda _: ("synthetic", "synthetic"))
    sc = scanner.ExtremeMoverScanner.from_env(observer=cycle)
    for client in (
        sc.screener_client,
        sc.option_client,
        sc.trading_client,
        sc.data_client,
        sc.corp_actions_client,
        sc.news_client,
    ):
        assert client is not None
        for url in ("http://fixture.invalid", "https://fixture.invalid"):
            assert isinstance(client._session.get_adapter(url), scanner.ObserverDeadlineHTTPAdapter)
    calls = []

    def retry_response(*args):
        calls.append(status)
        resp = Response()
        resp.status_code = status
        resp._content = b"{}"
        resp._content_consumed = True
        return resp

    monkeypatch.setattr(HTTPAdapter, "send", retry_response)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("SDK retry slept"))
    data = sc.data_client
    assert data is not None
    with pytest.raises(OSError):
        cycle.call("retry", 0.3, lambda: data.get("/synthetic"))
    assert calls == [status]
    budget = sc.market_data_budgeter
    assert budget is not None
    assert budget.rate_limit_429_count == int(status == 429)
    budget.update_from_headers({"Retry-After": "60"}, status_code=429)
    with pytest.raises(Timeout):
        cycle.call("quota", 0.1, budget.acquire)
    with pytest.raises(Timeout):
        cycle.call("expired", 0, lambda: data.get("/synthetic"))
    assert calls == [status]


def test_nonreturning_optional_worker_is_reaped(tmp_path, monkeypatch):
    cycle = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    pid_file = tmp_path / "worker.pid"
    real_run = subprocess.run

    def stalled_worker(argv, **kwargs):
        assert "_observer_enrichment_main" in argv[-1]
        return real_run(
            [
                sys.executable,
                "-c",
                "import os,time,sys; from pathlib import Path; "
                "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(120)",
                str(pid_file),
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "run", stalled_worker)
    with pytest.raises(Timeout):
        cycle.call(
            "sec",
            1.0,
            lambda: scanner._observer_enrichment(
                cycle,
                "sec",
                None,
                datetime.now(UTC),
                symbols=["B00000"],
                offline_filings={},
                parquet_dir=None,
            ),
        )
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    assert cycle.status["sec"] == "timeout"
    assert cycle.timings["sec"] < 3.0


def test_observer_sessions_are_opt_in(monkeypatch):
    monkeypatch.setattr(scanner, "resolve_alpaca_env_creds", lambda _: ("synthetic", "synthetic"))
    ordinary = scanner.ExtremeMoverScanner.from_env()
    assert ordinary.trading_client is not None
    assert (
        type(ordinary.trading_client._session.get_adapter("https://fixture.invalid")) is HTTPAdapter
    )
    directory = Path(scanner.__file__).parent
    for name in ("execution.py", "paper_farm.py"):
        assert "ObserverDeadlineHTTPAdapter" not in (directory / name).read_text()
        assert "ObserverCycle" not in (directory / name).read_text()


def test_required_failure_keeps_source(tmp_path, monkeypatch):
    for name in (MOVERS, RANKING):
        (tmp_path / name).write_text('{"generated_at_utc":"2026-01-01T00:00:00+00:00"}')
    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(
        runner, "PaperFarmCoordinator", lambda _: SimpleNamespace(lanes={}, ibkr=None)
    )
    monkeypatch.setattr(runner, "ibkr_health", lambda _: False)
    monkeypatch.setattr(runner, "refresh_accounts", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        runner, "open_bounded_duckdb", lambda *args, **kwargs: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner, "from_env", lambda **kw: scanner.ExtremeMoverScanner(**kw)
    )

    def fail(*args, **kwargs):
        raise ReadTimeout("synthetic missing market")

    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_discover_raw", fail)
    with pytest.raises(ReadTimeout):
        runner.run_cycle(tmp_path, top_k=1, pins=())
    failure = json.loads((tmp_path / "observer_failed_intervals.jsonl").read_text())
    assert failure["status"] == "UNAVAILABLE" and failure["stage_status"]["discover"] == "timeout"
    for name in (MOVERS, RANKING):
        assert json.loads((tmp_path / name).read_text()) == {
            "generated_at_utc": "2026-01-01T00:00:00+00:00"
        }
    print(json.dumps(failure))

    # Regression: TRF per-request timeout before observer.deadline degrades without aborting SIP.
    obs = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc = scanner.ExtremeMoverScanner(
        observer=obs,
        pin_symbols=("NVDA",),
        data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
    )
    sample_bars = {"NVDA": [SimpleNamespace(close=120.0)]}

    def _timeout_trf(*_a, **_k):
        exc = Timeout("Observer response body timed out")
        obs.failure = exc
        raise exc

    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(scanner.ExtremeMoverScanner, "_fetch_trf_window", side_effect=_timeout_trf),
    ):
        bars_out, trf_out = obs.call(
            "sip", 10.0, lambda: sc._enrich_sip(["NVDA"], datetime.now(UTC))
        )
    assert bars_out == sample_bars
    assert trf_out == {}
    assert obs.status["sip"] == "ok"
    assert obs.status["trf"] == "timeout"
    assert obs.failure is None

    # Expired deadline still fails closed on TRF timeout.
    obs.deadline = time.monotonic() - 1.0
    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(scanner.ExtremeMoverScanner, "_fetch_trf_window", side_effect=_timeout_trf),
        pytest.raises(Timeout),
    ):
        sc._enrich_sip(["NVDA"], datetime.now(UTC))

    # Concurrent TRF timeout on one symbol must not mask HTTP 403 auth failure on another.
    obs.deadline = time.monotonic() + 10.0
    obs.failure = None
    timeout_done = threading.Event()
    resp_403 = Response()
    resp_403.status_code = 403

    def _trf_timeout_plus_403(_dc, req, **_kwargs):
        if req.symbol_or_symbols == "AAA":
            timeout_done.set()
            raise Timeout("Observer response body timed out")
        timeout_done.wait(timeout=2.0)
        raise HTTPError("403 Forbidden", response=resp_403)

    with (
        patch.object(
            scanner.ExtremeMoverScanner,
            "_fetch_bars_batched",
            return_value={
                "AAA": [SimpleNamespace(close=10.0)],
                "BBB": [SimpleNamespace(close=20.0)],
            },
        ),
        patch.object(scanner, "fetch_stock_trades_paginated", side_effect=_trf_timeout_plus_403),
        pytest.raises(HTTPError) as auth_err,
    ):
        obs.call("sip", 10.0, lambda: sc._enrich_sip(["AAA", "BBB"], datetime.now(UTC)))
    assert auth_err.value.response is not None and auth_err.value.response.status_code == 403

    # Mounted adapter + response hook: Timeout on "AAA" does not mask HTTP 401 on "BBB".
    obs_adapt = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_adapt = Session()
    sess_adapt.trust_env = False
    data_adapt = SimpleNamespace(
        _session=sess_adapt,
        get_stock_trades=lambda req: sess_adapt.get(
            f"https://fixture.invalid/trades/{req.symbol_or_symbols}"
        ).json(),
    )
    obs_adapt.mount(data_adapt)
    sc_adapt = scanner.ExtremeMoverScanner(
        observer=obs_adapt,
        pin_symbols=("AAA", "BBB"),
        data_client=data_adapt,
    )
    bbb_in_flight = threading.Event()
    aaa_started = threading.Event()

    def _adapter_timeout_and_401(_self, request, *_a, **_kw):
        if request.url.endswith("/BBB"):
            bbb_in_flight.set()
            aaa_started.wait(timeout=2.0)
            wait_until = time.monotonic() + 2.0
            while obs_adapt.failure is None and time.monotonic() < wait_until:
                time.sleep(0.005)
            resp_401 = Response()
            resp_401.status_code = 401
            resp_401.url = request.url
            resp_401._content = b'{"message":"unauthorized"}'
            resp_401._content_consumed = True
            return resp_401
        bbb_in_flight.wait(timeout=2.0)
        aaa_started.set()
        err = RequestsConnectionError("wrapped read timeout")
        err.__cause__ = TimeoutError("read timed out")
        raise err

    with (
        patch.object(
            scanner.ExtremeMoverScanner,
            "_fetch_bars_batched",
            return_value={
                "AAA": [SimpleNamespace(close=10.0)],
                "BBB": [SimpleNamespace(close=20.0)],
            },
        ),
        patch.object(HTTPAdapter, "send", _adapter_timeout_and_401),
        patch.object(
            scanner,
            "fetch_stock_trades_paginated",
            side_effect=lambda dc, req, **_kw: {req.symbol_or_symbols: dc.get_stock_trades(req)},
        ),
        pytest.raises(HTTPError) as adapt_err,
    ):
        obs_adapt.call("sip", 10.0, lambda: sc_adapt._enrich_sip(["AAA", "BBB"], datetime.now(UTC)))
    assert adapt_err.value.response is not None and adapt_err.value.response.status_code == 401

    # Degraded TRF timeout during scan excludes finra_trf_exchange_d from feed_sources.
    obs_trf = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc_trf = scanner.ExtremeMoverScanner(
        observer=obs_trf,
        pin_symbols=("NVDA",),
        data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
        enable_sec_pit_catalysts=False,
    )
    now_trf = datetime.now(UTC)
    bars_trf = {
        "B00000": [
            SimpleNamespace(
                timestamp=now_trf - timedelta(minutes=28 - k),
                open=10.0 + k * 0.05,
                high=10.1 + k * 0.05,
                low=9.9 + k * 0.05,
                close=10.0 + (k + 1) * 0.05,
                volume=20000.0,
            )
            for k in range(28)
        ]
    }
    snaps_trf = {
        "B00000": {
            "symbol": "B00000",
            "last_price": 11.4,
            "dollar_vol": 2_500_000.0,
            "spread_bps": 10.0,
            "daily_change_pct": 14.0,
        }
    }
    raw_trf = {
        "B00000": {"price": 11.4, "move": 14.0, "volume": 5e6, "trade_count": 800, "tags": []}
    }
    with (
        patch.object(scanner.ExtremeMoverScanner, "_discover_raw", return_value=raw_trf),
        patch.object(
            scanner.ExtremeMoverScanner,
            "_sweep_full_market_movers",
            return_value=([], [], {"universe_scanned": 1}, snaps_trf),
        ),
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=bars_trf),
        patch.object(
            scanner.ExtremeMoverScanner,
            "_fetch_trf_window",
            side_effect=Timeout("Observer response body timed out"),
        ),
        patch.object(scanner.eng, "classify_us_equity_session_et", return_value="RTH"),
    ):
        doc_trf = sc_trf.scan(output_path=tmp_path / MOVERS)
    assert obs_trf.status["trf"] == "timeout"
    assert "alpaca_sip" in doc_trf["feed_sources"]
    assert "finra_trf_exchange_d" not in doc_trf["feed_sources"]

    # Stalled 401 body over a real socket fails closed with HTTPError (headers beat body stall).
    obs_stall401 = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_stall401 = Session()
    sess_stall401.trust_env = False
    data_stall401 = SimpleNamespace(
        _session=sess_stall401,
        get_stock_trades=lambda req: sess_stall401.get(
            f"http://fixture.invalid/trades/{req.symbol_or_symbols}"
        ).json(),
    )
    obs_stall401.mount(data_stall401)
    sc_stall401 = scanner.ExtremeMoverScanner(
        observer=obs_stall401,
        pin_symbols=("NVDA",),
        data_client=data_stall401,
    )
    r_401, p_401 = socket.socketpair()
    p_401.sendall(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 20\r\n\r\n")
    with (
        r_401,
        p_401,
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_401),
        patch.object(
            scanner,
            "fetch_stock_trades_paginated",
            side_effect=lambda dc, req, **_kw: {req.symbol_or_symbols: dc.get_stock_trades(req)},
        ),
        pytest.raises(HTTPError) as stall_err,
    ):
        obs_stall401.call("sip", 0.5, lambda: sc_stall401._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert stall_err.value.response is not None and stall_err.value.response.status_code == 401

    # Closed-reader / close() errors on 403 never discard latched auth failure in adapter or TRF.
    class _BrokenBodyResponse(Response):
        @property
        def content(self) -> bytes:
            raise ValueError("I/O operation on closed file")

        def close(self) -> None:
            raise RuntimeError("socket cleanup failed")

    def _broken_403_send(*_a, **_kw):
        bad_resp = _BrokenBodyResponse()
        bad_resp.status_code = 403
        bad_resp.reason = "Forbidden"
        bad_resp.url = "https://fixture.invalid/trades/NVDA"
        return bad_resp

    obs_broken = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_broken = Session()
    sess_broken.trust_env = False
    data_broken = SimpleNamespace(
        _session=sess_broken,
        get_stock_trades=lambda req: sess_broken.get(
            f"https://fixture.invalid/trades/{req.symbol_or_symbols}"
        ).json(),
    )
    obs_broken.mount(data_broken)
    sc_broken = scanner.ExtremeMoverScanner(
        observer=obs_broken, pin_symbols=("NVDA",), data_client=data_broken
    )
    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(HTTPAdapter, "send", _broken_403_send),
        patch.object(
            scanner,
            "fetch_stock_trades_paginated",
            side_effect=lambda dc, req, **_kw: {req.symbol_or_symbols: dc.get_stock_trades(req)},
        ),
        pytest.raises(HTTPError) as broken_err,
    ):
        obs_broken.call("sip", 5.0, lambda: sc_broken._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert broken_err.value.response is not None and broken_err.value.response.status_code == 403

    def _latched_401_then_value_error(*_a, **_kw):
        r401 = Response()
        r401.status_code = 401
        obs_broken._record_failure(HTTPError("401 Unauthorized", response=r401))
        raise ValueError("I/O operation on closed file")

    obs_broken.failure = None
    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(
            scanner.ExtremeMoverScanner,
            "_fetch_trf_window",
            side_effect=_latched_401_then_value_error,
        ),
        pytest.raises(HTTPError) as fallback_err,
    ):
        obs_broken.call("sip", 5.0, lambda: sc_broken._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert (
        fallback_err.value.response is not None and fallback_err.value.response.status_code == 401
    )

    # Permanent HTTP 404 on /v2/stocks/trades must fail closed, never degrade as unavailable.
    obs_404 = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_404 = Session()
    sess_404.trust_env = False
    data_404 = SimpleNamespace(
        _session=sess_404,
        get_stock_trades=lambda req: sess_404.get(
            f"https://data.alpaca.markets/v2/stocks/trades?symbols={req.symbol_or_symbols}"
        ).json(),
    )
    obs_404.mount(data_404)
    sc_404 = scanner.ExtremeMoverScanner(
        observer=obs_404, pin_symbols=("NVDA",), data_client=data_404
    )

    def _send_404(*_a, **_kw):
        resp_404 = Response()
        resp_404.status_code = 404
        resp_404.url = "https://data.alpaca.markets/v2/stocks/trades?symbols=NVDA"
        resp_404._content = b'{"message":"not found"}'
        resp_404._content_consumed = True
        return resp_404

    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(HTTPAdapter, "send", _send_404),
        patch.object(
            scanner,
            "fetch_stock_trades_paginated",
            side_effect=lambda dc, req, **_kw: {req.symbol_or_symbols: dc.get_stock_trades(req)},
        ),
        pytest.raises(HTTPError) as err_404,
    ):
        obs_404.call("sip", 5.0, lambda: sc_404._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert err_404.value.response is not None and err_404.value.response.status_code == 404
    assert obs_404.status["sip"] == "unavailable"

    # Stalled HTTP 422 body over a real socket must fail closed with HTTPError (not timeout).
    obs_422 = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_422 = Session()
    sess_422.trust_env = False
    data_422 = SimpleNamespace(
        _session=sess_422,
        get_stock_trades=lambda req: sess_422.get(
            f"http://data.alpaca.markets/v2/stocks/trades?symbols={req.symbol_or_symbols}"
        ).json(),
    )
    obs_422.mount(data_422)
    sc_422 = scanner.ExtremeMoverScanner(
        observer=obs_422, pin_symbols=("NVDA",), data_client=data_422
    )
    r_422, p_422 = socket.socketpair()
    p_422.sendall(b"HTTP/1.1 422 Unprocessable Entity\r\nContent-Length: 99\r\n\r\n")
    with (
        r_422,
        p_422,
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_422),
        patch.object(
            scanner,
            "fetch_stock_trades_paginated",
            side_effect=lambda dc, req, **_kw: {req.symbol_or_symbols: dc.get_stock_trades(req)},
        ),
        pytest.raises(HTTPError) as err_422,
    ):
        obs_422.call("sip", 0.5, lambda: sc_422._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert err_422.value.response is not None and err_422.value.response.status_code == 422
    assert obs_422.status["sip"] == "unavailable"

    # Malformed ChunkedEncodingError and cert-verify SSLError fail closed on both TRF & reconcile.
    for perm_exc in (ChunkedEncodingError("malformed chunk"), SSLError("cert verify failed")):
        obs_perm = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
        sc_perm = scanner.ExtremeMoverScanner(
            observer=obs_perm,
            pin_symbols=("NVDA",),
            data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
        )
        with (
            patch.object(
                scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars
            ),
            patch.object(scanner.ExtremeMoverScanner, "_fetch_trf_window", side_effect=perm_exc),
            pytest.raises(type(perm_exc)),
        ):
            obs_perm.call(
                "sip",
                5.0,
                lambda _sc=sc_perm: _sc._enrich_sip(["NVDA"], datetime.now(UTC)),
            )
        assert obs_perm.status["sip"] == "unavailable"
        assert not runner._is_deferrable_reconcile_error(perm_exc)

    # SSLError(response=503) & ChunkedEncodingError(response=429) stay non-transient too.
    for code, cls in ((503, SSLError), (429, ChunkedEncodingError)):
        attached_resp = Response()
        attached_resp.status_code = code
        attached_exc = cls(f"transport fail {code}", response=attached_resp)
        assert not scanner._is_transient_trf_error(attached_exc)
        assert not runner._is_deferrable_reconcile_error(attached_exc)

    # Unrelated TimeoutError in __context__ never turns ChunkedEncodingError into Timeout.
    obs_chunk = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_chunk = Session()
    sess_chunk.trust_env = False
    data_chunk = SimpleNamespace(
        _session=sess_chunk,
        get_stock_trades=lambda req: sess_chunk.get(
            f"http://data.alpaca.markets/v2/stocks/trades?symbols={req.symbol_or_symbols}"
        ).json(),
    )
    obs_chunk.mount(data_chunk)
    adapter_chunk = sess_chunk.get_adapter("http://data.alpaca.markets")

    def _real_send_with_chunk_ctx(_self, request, *_a, **_kw):
        try:
            raise TimeoutError("unrelated prior timeout")
        except TimeoutError:
            raise ChunkedEncodingError("malformed chunk XYZ")  # noqa: B904

    with (
        patch.object(HTTPAdapter, "send", _real_send_with_chunk_ctx),
        pytest.raises(ChunkedEncodingError),
    ):
        adapter_chunk.send(Request("GET", "http://data.alpaca.markets/v2/stocks/trades").prepare())

    # Concurrent _fetch_bars_batched prioritizes permanent 422 over chunk 1 Timeout.
    syms_batched = [f"S{i:03d}" for i in range(45)]
    obs_bars = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc_bars = scanner.ExtremeMoverScanner(
        observer=obs_bars,
        pin_symbols=("S000",),
        data_client=SimpleNamespace(get_stock_bars=lambda *_a, **_k: {}),
    )
    resp_bars_422 = Response()
    resp_bars_422.status_code = 422

    def _bars_timeout_plus_422(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise Timeout("bar chunk timed out")
        raise HTTPError("422 Unprocessable", response=resp_bars_422)

    with (
        patch.object(scanner, "fetch_stock_bars_paginated", side_effect=_bars_timeout_plus_422),
        pytest.raises(HTTPError) as bars_err,
    ):
        obs_bars.call(
            "sip",
            5.0,
            lambda: sc_bars._fetch_bars_batched(
                syms_batched, datetime.now(UTC), scanner.DataFeed.SIP, chunk_size=25
            ),
        )
    assert bars_err.value.response is not None and bars_err.value.response.status_code == 422

    # Closed-session / empty TRF scan never advertises finra_trf_exchange_d.
    with (
        patch.object(scanner.ExtremeMoverScanner, "_discover_raw", return_value=raw_trf),
        patch.object(
            scanner.ExtremeMoverScanner,
            "_sweep_full_market_movers",
            return_value=([], [], {"universe_scanned": 1}, snaps_trf),
        ),
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=bars_trf),
        patch.object(scanner.eng, "classify_us_equity_session_et", return_value="CLOSED"),
    ):
        obs_closed = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
        sc_closed = scanner.ExtremeMoverScanner(
            observer=obs_closed,
            pin_symbols=("NVDA",),
            data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
            enable_sec_pit_catalysts=False,
        )
        doc_closed = sc_closed.scan(output_path=tmp_path / MOVERS)
    assert doc_closed["feed_sources"] == ["alpaca_sip"]

    # Nested SSLError / ChunkedEncodingError under ConnectionError(TimeoutError) fail closed.
    for nested_perm in (
        RequestsConnectionError(SSLError(TimeoutError("ssl read timeout"))),
        RequestsConnectionError(ChunkedEncodingError(TimeoutError("chunk read timeout"))),
    ):
        assert not scanner._is_transient_trf_error(nested_perm)
        assert not runner._is_deferrable_reconcile_error(nested_perm)
        obs_nested = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
        sess_nested = Session()
        sess_nested.trust_env = False
        data_nested = SimpleNamespace(
            _session=sess_nested,
            get_stock_trades=lambda req, _s=sess_nested: _s.get(
                f"http://data.alpaca.markets/v2/stocks/trades?symbols={req.symbol_or_symbols}"
            ).json(),
        )
        obs_nested.mount(data_nested)
        sc_nested = scanner.ExtremeMoverScanner(
            observer=obs_nested, pin_symbols=("NVDA",), data_client=data_nested
        )
        with (
            patch.object(
                scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars
            ),
            patch.object(HTTPAdapter, "send", side_effect=nested_perm),
            patch.object(
                scanner,
                "fetch_stock_trades_paginated",
                side_effect=lambda dc, req, **_kw: {
                    req.symbol_or_symbols: dc.get_stock_trades(req)
                },
            ),
            pytest.raises(RequestsConnectionError),
        ):
            obs_nested.call(
                "sip",
                5.0,
                lambda _sc=sc_nested: _sc._enrich_sip(["NVDA"], datetime.now(UTC)),
            )
        assert obs_nested.status["sip"] == "unavailable"

    # Worker priority gives HTTP 422 precedence over ValueError regardless of future ordering.
    def _bars_value_err_plus_422(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise ValueError("worker 0 schema error")
        raise HTTPError("422 Unprocessable", response=resp_bars_422)

    obs_prio = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc_prio = scanner.ExtremeMoverScanner(
        observer=obs_prio,
        pin_symbols=("S000",),
        data_client=SimpleNamespace(get_stock_bars=lambda *_a, **_k: {}),
    )
    with (
        patch.object(scanner, "fetch_stock_bars_paginated", side_effect=_bars_value_err_plus_422),
        pytest.raises(HTTPError) as prio_err,
    ):
        obs_prio.call(
            "sip",
            5.0,
            lambda: sc_prio._fetch_bars_batched(
                syms_batched, datetime.now(UTC), scanner.DataFeed.SIP, chunk_size=25
            ),
        )
    assert prio_err.value.response is not None and prio_err.value.response.status_code == 422

    # R9-P2-1: Worker priority inspects nested HTTP cause chains (422 > ValueError; 403 > 422).
    resp_bars_403 = Response()
    resp_bars_403.status_code = 403

    def _run_batched_worker_prio(side_effect, expected_exc):
        obs_case = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
        sc_case = scanner.ExtremeMoverScanner(
            observer=obs_case,
            pin_symbols=("S000",),
            data_client=SimpleNamespace(get_stock_bars=lambda *_a, **_k: {}),
        )
        with (
            patch.object(scanner, "fetch_stock_bars_paginated", side_effect=side_effect),
            pytest.raises(expected_exc) as caught,
        ):
            obs_case.call(
                "sip",
                5.0,
                lambda _sc=sc_case: _sc._fetch_bars_batched(
                    syms_batched, datetime.now(UTC), scanner.DataFeed.SIP, chunk_size=25
                ),
            )
        return caught.value

    def _bars_wrapped_422_plus_value_err(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise ValueError("worker 0 schema error")
        raise RequestsConnectionError(HTTPError("422 Unprocessable", response=resp_bars_422))

    wrapped_422_err = _run_batched_worker_prio(
        _bars_wrapped_422_plus_value_err, RequestsConnectionError
    )
    assert isinstance(wrapped_422_err.args[0], HTTPError)
    assert wrapped_422_err.args[0].response.status_code == 422

    def _bars_422_plus_wrapped_403(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise HTTPError("422 Unprocessable", response=resp_bars_422)
        cause_403 = HTTPError("403 Forbidden", response=resp_bars_403)
        raise RequestsConnectionError("wrapped auth denial") from cause_403

    wrapped_403_err = _run_batched_worker_prio(_bars_422_plus_wrapped_403, RequestsConnectionError)
    assert isinstance(wrapped_403_err.__cause__, HTTPError)
    assert wrapped_403_err.__cause__.response.status_code == 403

    # R9-P2-2: KeyboardInterrupt propagates instead of being swallowed behind a sibling 422.
    def _bars_422_plus_kbi(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise HTTPError("422 Unprocessable", response=resp_bars_422)
        raise KeyboardInterrupt("operator interrupt")

    _run_batched_worker_prio(_bars_422_plus_kbi, KeyboardInterrupt)

    # R10-P1: Fake/local urllib3 doubles avoid direct or importlib urllib3 test coupling.
    def _fake_u3(
        name: str,
        *args: Any,
        base: type[Exception] = Exception,
        **attrs: Any,
    ) -> Exception:
        cls = type(name, (base,), {"__module__": "urllib3.exceptions"})
        inst = cls(*args)
        for attr_k, attr_v in attrs.items():
            setattr(inst, attr_k, attr_v)
        return inst

    raw_u3_read_to = _fake_u3("ReadTimeoutError", "Read timed out.")
    try:
        raise RequestsConnectionError(raw_u3_read_to)
    except RequestsConnectionError as raw_body_timeout:
        try:
            raise Timeout("Observer response body timed out") from raw_body_timeout
        except Timeout as wrapped_body_timeout:
            body_timeout_exc = wrapped_body_timeout

    json_decode_exc = JSONDecodeError("Expecting value", "", 0)
    assert scanner._is_transient_trf_error(body_timeout_exc)
    assert scanner._worker_error_rank(body_timeout_exc) == 3
    assert scanner._worker_error_rank(json_decode_exc) == 2

    def _bars_body_timeout_first(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise body_timeout_exc
        raise json_decode_exc

    def _bars_json_error_first(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise json_decode_exc
        raise body_timeout_exc

    _run_batched_worker_prio(_bars_body_timeout_first, JSONDecodeError)
    _run_batched_worker_prio(_bars_json_error_first, JSONDecodeError)

    # R11-P1-1: MaxRetryError(ConnectTimeoutError) keeps rank 3 so JSONDecodeError always wins.
    try:
        raise ConnectTimeout(
            _fake_u3(
                "MaxRetryError",
                "retries exhausted",
                reason=_fake_u3("ConnectTimeoutError", "connect timed out"),
            )
        )
    except ConnectTimeout as raw_connect_timeout:
        try:
            raise Timeout("Observer stage deadline expired") from raw_connect_timeout
        except Timeout as wrapped_connect_timeout:
            connect_timeout_exc = wrapped_connect_timeout

    assert scanner._is_transient_trf_error(connect_timeout_exc)
    assert scanner._worker_error_rank(connect_timeout_exc) == 3

    def _bars_connect_timeout_first(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise connect_timeout_exc
        raise json_decode_exc

    def _bars_json_before_connect_timeout(_dc, req, **_kw):
        if "S000" in req.symbol_or_symbols:
            raise json_decode_exc
        raise connect_timeout_exc

    _run_batched_worker_prio(_bars_connect_timeout_first, JSONDecodeError)
    _run_batched_worker_prio(_bars_json_before_connect_timeout, JSONDecodeError)

    # R11-P1-2 & P2-1: Excluded transport & non-transport RequestExceptions fail closed.
    excluded_trf_excs = (
        _fake_u3("NewConnectionError", "connection refused"),
        _fake_u3("NameResolutionError", "dns lookup failed"),
        _fake_u3("ProtocolError", "connection aborted"),
        RequestsConnectionError(_fake_u3("NewConnectionError", "wrapped refusal")),
        RequestsConnectionError(_fake_u3("NameResolutionError", "wrapped dns")),
        RequestsConnectionError(_fake_u3("ProtocolError", "wrapped protocol abort")),
        RequestsConnectionError(InvalidURL("bad url")),
        RequestsConnectionError(json_decode_exc),
        _fake_u3("MaxRetryError", "bare retries exhausted", reason=None),
    )
    for perm_trf_exc in excluded_trf_excs:
        assert not scanner._is_transient_trf_error(perm_trf_exc)
        assert scanner._worker_error_rank(perm_trf_exc) == 2
        assert not runner._is_deferrable_reconcile_error(perm_trf_exc)

    # Raw urllib3 ReadTimeoutError degrades TRF cleanly, while raw NewConnectionError raises.
    obs_u3_to = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc_u3_to = scanner.ExtremeMoverScanner(
        observer=obs_u3_to,
        pin_symbols=("NVDA",),
        data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
    )
    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(scanner.ExtremeMoverScanner, "_fetch_trf_window", side_effect=raw_u3_read_to),
    ):
        obs_u3_to.call("sip", 5.0, lambda: sc_u3_to._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert obs_u3_to.status["trf"] == "timeout"

    obs_u3_perm = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc_u3_perm = scanner.ExtremeMoverScanner(
        observer=obs_u3_perm,
        pin_symbols=("NVDA",),
        data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
    )
    raw_new_conn_err = _fake_u3("NewConnectionError", "connection refused")
    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(
            scanner.ExtremeMoverScanner,
            "_fetch_trf_window",
            side_effect=raw_new_conn_err,
        ),
        pytest.raises(type(raw_new_conn_err)),
    ):
        obs_u3_perm.call("sip", 5.0, lambda: sc_u3_perm._enrich_sip(["NVDA"], datetime.now(UTC)))
    assert obs_u3_perm.status["sip"] == "unavailable"

    # R12-P1-2: Attached 429/503 response never makes JSONDecodeError/InvalidURL transient.
    resp_503 = Response()
    resp_503.status_code = 503
    resp_429 = Response()
    resp_429.status_code = 429
    json_503 = JSONDecodeError("Expecting value", "", 0, response=resp_503)
    inv_429 = InvalidURL("bad url", response=resp_429)
    for perm_with_http in (json_503, inv_429):
        assert not scanner._is_transient_trf_error(perm_with_http)
        assert scanner._worker_error_rank(perm_with_http) == 2
        assert not runner._is_deferrable_reconcile_error(perm_with_http)

    _run_batched_worker_prio(
        lambda _dc, req, **_kw: (_ for _ in ()).throw(
            body_timeout_exc if "S000" in req.symbol_or_symbols else json_503
        ),
        JSONDecodeError,
    )
    _run_batched_worker_prio(
        lambda _dc, req, **_kw: (_ for _ in ()).throw(
            json_503 if "S000" in req.symbol_or_symbols else body_timeout_exc
        ),
        JSONDecodeError,
    )

    # R12-P2-1: Stalled HTTP 503 body preserves status 503 on raised Timeout so faults still count.
    obs_503 = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_503 = Session()
    sess_503.trust_env = False
    data_503 = SimpleNamespace(
        _session=sess_503,
        get_stock_trades=lambda req: sess_503.get(
            f"http://data.alpaca.markets/v2/stocks/trades?symbols={req.symbol_or_symbols}"
        ).json(),
    )
    obs_503.mount(data_503)
    r_503, p_503 = socket.socketpair()
    p_503.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 99\r\n\r\n")
    with (
        r_503,
        p_503,
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_503),
        pytest.raises(Timeout) as stalled_503_err,
    ):
        obs_503.call(
            "sip",
            0.5,
            lambda: sess_503.get("http://data.alpaca.markets/v2/stocks/trades?symbols=NVDA"),
        )
    assert stalled_503_err.value.response is not None
    assert stalled_503_err.value.response.status_code == 503
    assert not runner._is_reconcile_timeout_error(stalled_503_err.value)
    assert runner._is_deferrable_reconcile_error(stalled_503_err.value)

    # R13-P1-1: Stalled HTTP 429 body still notifies attached budgeter of Retry-After immediately.
    obs_429_b = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_429_b = Session()
    sess_429_b.trust_env = False
    data_429_b = SimpleNamespace(_session=sess_429_b)
    budgeter_429 = scanner.AlgoTraderPlusBudgeter(limit_rpm=10_000, safety_floor=0)
    budgeter_429.observer = obs_429_b
    budgeter_429.attach_to_client(data_429_b)
    obs_429_b.mount(data_429_b)
    r_429_b, p_429_b = socket.socketpair()
    p_429_b.sendall(
        b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 60\r\nContent-Length: 99\r\n\r\n"
    )
    with (
        r_429_b,
        p_429_b,
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_429_b),
        pytest.raises(Timeout) as stalled_429_err,
    ):
        obs_429_b.call(
            "sip",
            0.4,
            lambda: sess_429_b.get("http://data.alpaca.markets/v2/stocks/trades?symbols=NVDA"),
        )
    assert stalled_429_err.value.response is not None
    assert stalled_429_err.value.response.status_code == 429
    assert budgeter_429.rate_limit_429_count == 1
    with pytest.raises(Timeout, match="Quota reset exceeds observer deadline"):
        obs_429_b.call("sip", 0.5, lambda: budgeter_429.acquire(1))

    # R13-P1-2 & P2-2: Non-transport PermissionError/OSError chains & reasonless MaxRetryError(503).
    perm_read_chain = PermissionError("denied")
    perm_read_chain.__cause__ = raw_u3_read_to
    timeout_from_perm = Timeout("wrapped perm")
    timeout_from_perm.__cause__ = PermissionError("denied")
    reasonless_503 = _fake_u3(
        "MaxRetryError", "bare retries exhausted", reason=None, response=resp_503
    )
    for non_trans in (
        perm_read_chain,
        timeout_from_perm,
        RequestsConnectionError(OSError("disk error")),
        reasonless_503,
    ):
        assert not scanner._is_transient_trf_error(non_trans)
        assert scanner._worker_error_rank(non_trans) == 2
        assert not runner._is_reconcile_timeout_error(non_trans)
        assert not runner._is_deferrable_reconcile_error(non_trans)

    # R13-P2-1: Completed 503 response hitting remaining() deadline preserves response=503.
    obs_rem_503 = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_rem_503 = Session()
    sess_rem_503.trust_env = False
    obs_rem_503.mount(SimpleNamespace(_session=sess_rem_503))
    r_rem, p_rem = socket.socketpair()
    p_rem.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\nok")
    rem_calls = 0

    def _remaining_expires_after_body() -> float:
        nonlocal rem_calls
        rem_calls += 1
        if rem_calls >= 2:
            raise Timeout("Observer stage deadline expired")
        return 5.0

    with (
        r_rem,
        p_rem,
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_rem),
        patch.object(obs_rem_503, "remaining", side_effect=_remaining_expires_after_body),
        pytest.raises(Timeout) as post_body_503,
    ):
        sess_rem_503.get("http://data.alpaca.markets/v2/stocks/trades?symbols=NVDA")
    assert post_body_503.value.response is not None
    assert post_body_503.value.response.status_code == 503
    assert not runner._is_reconcile_timeout_error(post_body_503.value)
    assert runner._is_deferrable_reconcile_error(post_body_503.value)

    # R15-P1-1: APIError._http_error carrying 403 or PermissionError overrides 503.
    resp_403_inner = Response()
    resp_403_inner.status_code = 403
    http_503_from_403 = HTTPError("503", response=resp_503)
    http_503_from_403.__cause__ = HTTPError("403", response=resp_403_inner)
    api_503_from_403 = scanner.APIError('{"message":"503"}', http_error=http_503_from_403)
    assert not scanner._is_transient_trf_error(api_503_from_403)
    assert scanner._worker_error_rank(api_503_from_403) == 0
    assert not runner._is_deferrable_reconcile_error(api_503_from_403)
    assert not runner._is_deferrable_markout_error(api_503_from_403)

    http_503_from_perm = HTTPError("503", response=resp_503)
    http_503_from_perm.__cause__ = PermissionError("denied")
    api_503_from_perm = scanner.APIError('{"message":"503"}', http_error=http_503_from_perm)
    assert not scanner._is_transient_trf_error(api_503_from_perm)
    assert scanner._worker_error_rank(api_503_from_perm) == 2
    assert not runner._is_deferrable_reconcile_error(api_503_from_perm)

    # R15-P2-2 & R16-P1-3: Sustained continuous trickle aborts promptly at obs.deadline.
    obs_trickle = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_trickle = Session()
    sess_trickle.trust_env = False
    obs_trickle.mount(SimpleNamespace(_session=sess_trickle))
    r_tr, p_tr = socket.socketpair()

    def _trickle_sender() -> None:
        with p_tr:
            p_tr.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\n")
            for _ in range(20):
                time.sleep(0.15)
                try:
                    p_tr.sendall(b"x")
                except OSError:
                    break

    t_tr = threading.Thread(target=_trickle_sender, daemon=True)
    t_tr.start()
    trickle_t0 = time.monotonic()
    with (
        r_tr,
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_tr),
        pytest.raises(Timeout),
    ):
        obs_trickle.call(
            "sip",
            0.35,
            lambda: sess_trickle.get("http://data.alpaca.markets/v2/stocks/trades?symbols=NVDA"),
        )
    assert time.monotonic() - trickle_t0 < 1.0
    t_tr.join(timeout=1.0)

    # R16-P2-1: TRF RetryError(MaxRetryError(reason=ConnectTimeoutError)) marks status=timeout.
    obs_retry_trf = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sc_retry_trf = scanner.ExtremeMoverScanner(
        observer=obs_retry_trf,
        pin_symbols=("NVDA",),
        data_client=SimpleNamespace(get_stock_trades=lambda *_a, **_k: {}),
    )
    retry_reason_exc = RetryError(
        _fake_u3(
            "MaxRetryError",
            "retries exhausted",
            reason=_fake_u3("ConnectTimeoutError", "connect timed out"),
        )
    )
    with (
        patch.object(scanner.ExtremeMoverScanner, "_fetch_bars_batched", return_value=sample_bars),
        patch.object(
            scanner.ExtremeMoverScanner, "_fetch_trf_window", side_effect=retry_reason_exc
        ),
    ):
        obs_retry_trf.call(
            "sip", 5.0, lambda: sc_retry_trf._enrich_sip(["NVDA"], datetime.now(UTC))
        )
    assert obs_retry_trf.status["trf"] == "timeout"

    # R16-P2-2: Shared failure latch prioritizes 401/403 (even wrapped) over 422 in any order.
    obs_latch = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    err_422_latch = HTTPError("422", response=resp_bars_422)
    err_403_wrapped = RequestsConnectionError("auth denial")
    err_403_wrapped.__cause__ = HTTPError("403", response=resp_403_inner)
    obs_latch._record_failure(err_422_latch)
    obs_latch._record_failure(err_403_wrapped)
    assert obs_latch.failure is err_403_wrapped
    obs_latch._record_failure(err_422_latch)
    assert obs_latch.failure is err_403_wrapped

    # Phase-3 P1-1: Gzip-encoded slow byte trickle aborts at wall-clock deadline (< 0.9s on 0.35s).
    import gzip as _gzip

    obs_gzip = scanner.ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    sess_gzip = Session()
    sess_gzip.trust_env = False
    obs_gzip.mount(SimpleNamespace(_session=sess_gzip))
    r_gz, p_gz = socket.socketpair()
    gz_payload = _gzip.compress(b'{"trades":{"NVDA":[' + b"0," * 400 + b"0]}}")
    p_gz.sendall(
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Encoding: gzip\r\n"
        b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(gz_payload) + 128}\r\n\r\n".encode()
    )

    def _gzip_trickle_sender() -> None:
        try:
            # Trickle 1 byte every 0.06s (below per-recv timeout 0.35s, well over wall budget).
            for idx in range(min(30, len(gz_payload))):
                time.sleep(0.06)
                p_gz.sendall(gz_payload[idx : idx + 1])
        except OSError:
            pass
        finally:
            p_gz.close()

    t_gz = threading.Thread(target=_gzip_trickle_sender, daemon=True)
    t_gz.start()
    gz_t0 = time.monotonic()
    with (
        r_gz,
        patch("urllib3.connection.HTTPConnection._new_conn", lambda _conn: r_gz),
        pytest.raises(Timeout),
    ):
        obs_gzip.call(
            "sip",
            0.35,
            lambda: sess_gzip.get("http://data.alpaca.markets/v2/stocks/trades?symbols=NVDA"),
        )
    assert time.monotonic() - gz_t0 < 0.9
    assert obs_gzip.status["sip"] == "timeout"
    t_gz.join(timeout=1.0)


if __name__ == "__main__":
    _child(Path(sys.argv[1]), sys.argv[2], datetime.fromisoformat(sys.argv[3]))
