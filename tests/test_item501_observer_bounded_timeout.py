"""Original-synthetic observer cycles, using an unnamed socket pair for stalled reads."""

from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from requests import Response, Session
from requests.adapters import HTTPAdapter
from requests.exceptions import ReadTimeout, Timeout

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
            "prev_close": 10.0,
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
    killed = tmp_path / "terminated"
    killed.mkdir()
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time\n"
            "from concurrent.futures import ThreadPoolExecutor\n"
            "from threading import Event\n"
            "from pathlib import Path\n"
            "from datetime import UTC, datetime\n"
            "from tier0_sota.live.runner import _observer_publication\n"
            "with _observer_publication(Path.cwd(), datetime.now(UTC), time.monotonic()):\n"
            "    with ThreadPoolExecutor(1) as pool:\n"
            "        started = Event()\n"
            "        task = pool.submit(lambda: (started.set(), time.sleep(20)))\n"
            "        started.wait()\n"
            "        Path('ready').touch()\n"
            "        task.result()",
        ],
        cwd=killed,
    ) as child:
        try:
            deadline = time.monotonic() + 30
            while not (killed / "ready").exists():
                assert child.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            child.terminate()
            assert child.wait(timeout=1) == -signal.SIGTERM
        finally:
            if child.poll() is None:
                child.kill()
    status = json.loads((killed / "paper_farm_live_auto_entry_status.json").read_text())
    interval = json.loads((killed / "observer_failed_intervals.jsonl").read_text())
    assert status["status"] == interval["status"] == "UNAVAILABLE"
    assert status["error"] == interval["error"] == "SIGTERM"
    assert status["scan_rows"] is None and status["failed_at_utc"] == interval["failed_at_utc"]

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
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(ReadTimeout):
        runner.run_cycle(tmp_path, top_k=1, pins=())
    failure = json.loads((tmp_path / "observer_failed_intervals.jsonl").read_text())
    assert failure["status"] == "UNAVAILABLE" and failure["stage_status"]["discover"] == "timeout"
    assert signal.getsignal(signal.SIGTERM) == previous
    for name in (MOVERS, RANKING):
        assert json.loads((tmp_path / name).read_text()) == {
            "generated_at_utc": "2026-01-01T00:00:00+00:00"
        }
    print(json.dumps(failure))

    def no_space(*args, **kwargs):
        raise OSError("status disk full")

    monkeypatch.setattr(runner, "_atomic_write_json", no_space)
    log = tmp_path / "observer_failed_intervals.jsonl"
    for writable in (True, False):
        if not writable:
            log.unlink()
            log.mkdir()
        original = PermissionError("refused synthetic account")
        with (
            pytest.raises(PermissionError) as caught,
            runner._observer_publication(tmp_path, datetime.now(UTC), time.monotonic()),
        ):
            raise original
        assert caught.value is original
        if writable:
            assert json.loads(log.read_text().splitlines()[-1])["error"] == "PermissionError"
        else:
            assert any("log append failed" in note for note in original.__notes__)


if __name__ == "__main__":
    _child(Path(sys.argv[1]), sys.argv[2], datetime.fromisoformat(sys.argv[3]))
