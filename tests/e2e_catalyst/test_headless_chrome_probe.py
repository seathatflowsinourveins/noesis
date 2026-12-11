"""Unit and fault-injection tests for the shared headless Chrome CDP probe helper."""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import pytest
from tests.e2e_catalyst import conftest as catalyst_conftest

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


def test_headless_chrome_lock_path_is_shared_per_xdist_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Competing workers in the same xdist run must resolve the exact same lock file path."""
    monkeypatch.setenv("PYTEST_XDIST_TESTRUNUID", "run-abc-123")
    p1 = catalyst_conftest._headless_chrome_lock_path()
    p2 = catalyst_conftest._headless_chrome_lock_path()
    assert p1 == p2
    assert p1.parent == Path(tempfile.gettempdir())
    assert p1.name == "tier0_headless_chrome_run-abc-123.lock"

    monkeypatch.delenv("PYTEST_XDIST_TESTRUNUID", raising=False)
    default_path = catalyst_conftest._headless_chrome_lock_path()
    assert default_path.parent == Path(tempfile.gettempdir())
    assert default_path.name == "tier0_headless_chrome_default.lock"


@pytest.mark.skipif(os.name != "posix", reason="fcntl.flock cross-process test is POSIX-only")
def test_headless_chrome_serial_lock_prevents_concurrent_overlap(
    tmp_path: Path,
) -> None:
    """Two competing worker processes sharing PYTEST_XDIST_TESTRUNUID must serialize strictly."""
    uid = f"serial-test-{os.getpid()}"
    worker_script = (
        "import json, sys, time\n"
        "from tests.e2e_catalyst.conftest import _headless_chrome_serial_lock\n"
        "with _headless_chrome_serial_lock():\n"
        "    t0 = time.monotonic()\n"
        "    time.sleep(0.18)\n"
        "    t1 = time.monotonic()\n"
        "print(json.dumps({'start': t0, 'end': t1}))\n"
    )
    env = {
        **os.environ,
        "PYTEST_XDIST_TESTRUNUID": uid,
        "PYTHONPATH": f"{catalyst_conftest.REPO_ROOT / 'src'}:{catalyst_conftest.REPO_ROOT}",
    }
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(2)
    ]
    intervals: list[tuple[float, float]] = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=15.0)
        assert proc.returncode == 0, stderr
        rec = json.loads(stdout.strip())
        intervals.append((float(rec["start"]), float(rec["end"])))

    intervals.sort()
    first_start, first_end = intervals[0]
    second_start, second_end = intervals[1]
    assert first_end > first_start
    assert second_end > second_start
    assert second_start >= first_end - 1e-4, (
        f"Expected serialized non-overlapping intervals, got {intervals}"
    )

    lock_file = Path(tempfile.gettempdir()) / f"tier0_headless_chrome_{uid}.lock"
    lock_file.unlink(missing_ok=True)


def test_probe_retries_only_devtools_active_port_timeout_and_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient _DevToolsActivePortTimeout retries within single consolidated budget."""
    monkeypatch.setattr(catalyst_conftest, "find_headless_chrome", lambda: "/fake/chrome")
    seen_dirs: list[Path] = []

    def _fake_capture(
        *,
        chrome_bin: str,
        url: str,
        cdp_dir: Path,
        timeout_s: float,
        capture_dom: bool = True,
    ) -> tuple[int, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], str]:
        del chrome_bin, url, timeout_s, capture_dom
        seen_dirs.append(cdp_dir)
        assert cdp_dir.is_dir()
        if len(seen_dirs) < 3:
            raise catalyst_conftest._DevToolsActivePortTimeout(
                f"startup timeout on call {len(seen_dirs)}"
            )
        return (0, "<html>ok</html>", (), (), (), "")

    monkeypatch.setattr(catalyst_conftest, "_run_cdp_telemetry_capture", _fake_capture)
    res = catalyst_conftest.probe_headless_chrome(
        "http://127.0.0.1:18010/",
        user_data_dir=tmp_path / "chrome_retry_ok",
        capture_cdp=True,
        max_startup_attempts=3,
        retry_backoff_s=0.0,
    )
    assert res.returncode == 0
    assert res.dom_html == "<html>ok</html>"
    assert len(seen_dirs) == 3
    assert len(set(seen_dirs)) == 3
    # Every per-attempt TemporaryDirectory is cleaned up on return.
    assert all(not d.exists() for d in seen_dirs)


def test_probe_exhausted_startup_timeout_preserves_all_attempt_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausting the startup retry budget surfaces diagnostics from every failed attempt."""
    monkeypatch.setattr(catalyst_conftest, "find_headless_chrome", lambda: "/fake/chrome")
    calls = 0

    def _always_startup_timeout(**kwargs: Any) -> Any:
        nonlocal calls
        del kwargs
        calls += 1
        raise catalyst_conftest._DevToolsActivePortTimeout(
            f"Timed out waiting for DevToolsActivePort (stderr=err-{calls})"
        )

    monkeypatch.setattr(catalyst_conftest, "_run_cdp_telemetry_capture", _always_startup_timeout)
    with pytest.raises(catalyst_conftest._DevToolsActivePortTimeout) as exc_info:
        catalyst_conftest.probe_headless_chrome(
            "http://127.0.0.1:18010/",
            user_data_dir=tmp_path / "chrome_exhausted",
            capture_cdp=True,
            max_startup_attempts=3,
            retry_backoff_s=0.0,
        )

    assert calls == 3
    msg = str(exc_info.value)
    assert "3 attempts" in msg
    assert "[attempt 1/3]" in msg and "err-1" in msg
    assert "[attempt 2/3]" in msg and "err-2" in msg
    assert "[attempt 3/3]" in msg and "err-3" in msg


def test_probe_non_startup_timeout_fails_immediately_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-startup TimeoutError (e.g. /json/list or socket timeout) must propagate on attempt 1."""
    monkeypatch.setattr(catalyst_conftest, "find_headless_chrome", lambda: "/fake/chrome")
    calls = 0

    def _page_target_timeout(**kwargs: Any) -> Any:
        nonlocal calls
        del kwargs
        calls += 1
        raise TimeoutError("Chrome CDP /json/list did not expose a page target")

    monkeypatch.setattr(catalyst_conftest, "_run_cdp_telemetry_capture", _page_target_timeout)
    with pytest.raises(TimeoutError, match="did not expose a page target") as exc_info:
        catalyst_conftest.probe_headless_chrome(
            "http://127.0.0.1:18010/",
            user_data_dir=tmp_path / "chrome_non_startup",
            capture_cdp=True,
            max_startup_attempts=3,
            retry_backoff_s=0.0,
        )

    assert type(exc_info.value) is TimeoutError
    assert calls == 1


def test_probe_nonzero_exit_does_not_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nonzero Chrome exit returns immediately on attempt 1 without retrying."""
    monkeypatch.setattr(catalyst_conftest, "find_headless_chrome", lambda: "/fake/chrome")
    calls = 0

    def _nonzero_exit(**kwargs: Any) -> Any:
        nonlocal calls
        del kwargs
        calls += 1
        return (21, "", (), (), (), "fatal crash")

    monkeypatch.setattr(catalyst_conftest, "_run_cdp_telemetry_capture", _nonzero_exit)
    res = catalyst_conftest.probe_headless_chrome(
        "http://127.0.0.1:18010/",
        user_data_dir=tmp_path / "chrome_nonzero",
        capture_cdp=True,
        max_startup_attempts=3,
        retry_backoff_s=0.0,
    )
    assert calls == 1
    assert res.returncode == 21
    assert res.stderr_excerpt == "fatal crash"


def test_isolated_chrome_env_does_not_mutate_parent_environ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-attempt XDG config/cache isolation leaves os.environ untouched."""
    monkeypatch.setenv("XDG_CONFIG_HOME", "/parent/config")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    attempt_dir = tmp_path / "attempt_1"
    attempt_dir.mkdir()

    chrome_env = catalyst_conftest._isolated_chrome_env(attempt_dir)
    assert Path(chrome_env["XDG_CONFIG_HOME"]) == attempt_dir / "xdg_config"
    assert Path(chrome_env["XDG_CACHE_HOME"]) == attempt_dir / "xdg_cache"
    assert (attempt_dir / "xdg_config").is_dir()
    assert (attempt_dir / "xdg_cache").is_dir()
    assert os.environ["XDG_CONFIG_HOME"] == "/parent/config"
    assert "XDG_CACHE_HOME" not in os.environ


# ---------------------------------------------------------------------------
# /json/list page-target wait: offline fault injection against a loopback stub
# ---------------------------------------------------------------------------
_PAGE_WS_URL = "ws://127.0.0.1:1/devtools/page/SYNTHETIC"
_NO_PAGE_TARGET_BODIES: dict[str, list[dict[str, str]]] = {
    "empty_list": [],
    "non_page_target": [{"type": "service_worker", "webSocketDebuggerUrl": _PAGE_WS_URL}],
    "page_without_ws_url": [{"type": "page", "webSocketDebuggerUrl": ""}],
}


class _JsonListStub:
    """Loopback stand-in for Chrome's DevTools HTTP endpoint that counts ``/json/list`` polls."""

    def __init__(self, targets_for_poll: Callable[[int], list[dict[str, str]]]) -> None:
        self.request_times: list[float] = []
        self.paths: list[str] = []
        stub = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                stub.paths.append(self.path)
                stub.request_times.append(time.monotonic())
                body = json.dumps(targets_for_poll(len(stub.request_times))).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    @property
    def request_count(self) -> int:
        return len(self.request_times)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


@contextlib.contextmanager
def _json_list_stub(
    targets_for_poll: Callable[[int], list[dict[str, str]]],
) -> Generator[_JsonListStub]:
    stub = _JsonListStub(targets_for_poll)
    try:
        yield stub
    finally:
        stub.close()


class _FakeChromeProcess:
    """``Popen`` stand-in: no real process, and a pid above any Linux process-group id."""

    pid = 2**22 + 4242

    def __init__(self, exit_code: Callable[[], int | None]) -> None:
        self._exit_code = exit_code
        self.terminate_calls = 0

    def poll(self) -> int | None:
        return self._exit_code()

    def terminate(self) -> None:
        self.terminate_calls += 1

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        return self._exit_code() or 0

    def kill(self) -> None:
        raise AssertionError("the fake Chrome always exits on terminate()")


def _install_fake_chrome(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cdp_dir: Path,
    cdp_port: int,
    exit_code: Callable[[], int | None] = lambda: None,
    stderr_bytes: bytes = b"",
) -> tuple[_FakeChromeProcess, list[tuple[int, int]]]:
    """Replace Chrome's ``Popen`` and the process-group kill: nothing real runs or is signalled."""
    fake_proc = _FakeChromeProcess(exit_code)
    killed_groups: list[tuple[int, int]] = []

    def _fake_popen(argv: list[str], **kwargs: Any) -> _FakeChromeProcess:
        assert f"--user-data-dir={cdp_dir}" in argv
        assert "--remote-debugging-port=0" in argv
        kwargs["stderr"].write(stderr_bytes)
        (cdp_dir / "DevToolsActivePort").write_text(
            f"{cdp_port}\n/devtools/browser/SYNTHETIC\n", encoding="utf-8"
        )
        return fake_proc

    def _record_killpg(pgid: int, sig: int) -> None:
        killed_groups.append((pgid, sig))

    monkeypatch.setattr(catalyst_conftest.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(catalyst_conftest.os, "killpg", _record_killpg, raising=False)
    return fake_proc, killed_groups


def _assert_fake_chrome_reaped(
    fake_proc: _FakeChromeProcess, killed_groups: list[tuple[int, int]]
) -> None:
    assert fake_proc.terminate_calls == 1
    if os.name == "posix":
        assert killed_groups == [(_FakeChromeProcess.pid, signal.SIGKILL)]


class _PageTargetReached(RuntimeError):
    """Sentinel: the page-target wait handed a websocket URL to the CDP connect step."""


def test_cdp_target_wait_sleeps_between_empty_json_list_polls_until_page_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 200 ``[]`` answers are paced by a real sleep; the wait ends on the first page target."""
    empty_polls = 4

    def _targets(poll: int) -> list[dict[str, str]]:
        if poll <= empty_polls:
            return []
        return [{"type": "page", "webSocketDebuggerUrl": _PAGE_WS_URL}]

    def _stop_at_ws_connect(ws_url: str, timeout_s: float) -> Any:
        del timeout_s
        raise _PageTargetReached(ws_url)

    monkeypatch.setattr(catalyst_conftest, "_connect_loopback_cdp_ws", _stop_at_ws_connect)
    with _json_list_stub(_targets) as stub:
        fake_proc, killed_groups = _install_fake_chrome(
            monkeypatch, cdp_dir=tmp_path, cdp_port=stub.port
        )
        with pytest.raises(_PageTargetReached, match=_PAGE_WS_URL):
            catalyst_conftest._run_cdp_telemetry_capture(
                chrome_bin="/fake/chrome",
                url="http://127.0.0.1:18010/",
                cdp_dir=tmp_path,
                timeout_s=30.0,
            )

    assert stub.paths == ["/json/list"] * (empty_polls + 1)
    gaps = [b - a for a, b in zip(stub.request_times, stub.request_times[1:], strict=False)]
    # time.sleep(0.05) never returns early, so a busy-spin shows up as a sub-interval gap.
    assert min(gaps) >= 0.045, f"busy-spin between /json/list polls: gaps={gaps}"
    _assert_fake_chrome_reaped(fake_proc, killed_groups)


@pytest.mark.parametrize("body_name", sorted(_NO_PAGE_TARGET_BODIES))
def test_cdp_target_wait_bounds_polls_and_times_out_when_no_page_target_appears(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body_name: str,
) -> None:
    """A 300ms budget of HTTP 200 answers without a usable page target costs a handful of polls."""
    with _json_list_stub(lambda _poll: _NO_PAGE_TARGET_BODIES[body_name]) as stub:
        fake_proc, killed_groups = _install_fake_chrome(
            monkeypatch, cdp_dir=tmp_path, cdp_port=stub.port, stderr_bytes=b"synthetic stderr tail"
        )
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="did not expose a page target") as exc_info:
            catalyst_conftest._run_cdp_telemetry_capture(
                chrome_bin="/fake/chrome",
                url="http://127.0.0.1:18010/",
                cdp_dir=tmp_path,
                timeout_s=0.3,
            )
        elapsed = time.monotonic() - started

    assert type(exc_info.value) is TimeoutError
    assert "Chrome stderr (tail): synthetic stderr tail" in str(exc_info.value)
    assert elapsed >= 0.3
    assert 1 <= stub.request_count <= 15, f"busy-spin: {stub.request_count} polls in 300ms"
    assert set(stub.paths) == {"/json/list"}
    _assert_fake_chrome_reaped(fake_proc, killed_groups)


class _FakeClock:
    """Virtual ``time`` for the capture helper: ``sleep`` only advances ``monotonic``."""

    def __init__(self, max_monotonic_calls: int) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._monotonic_calls = 0
        self._max_monotonic_calls = max_monotonic_calls

    def monotonic(self) -> float:
        self._monotonic_calls += 1
        if self._monotonic_calls > self._max_monotonic_calls:
            raise AssertionError("page-target wait is spinning without advancing its clock")
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.parametrize(
    ("timeout_s", "expected_budget_s"),
    [(0.3, 0.3), (2.0, 2.0), (60.0, 15.0)],
)
def test_cdp_target_wait_budget_is_min_of_15s_and_timeout_s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout_s: float,
    expected_budget_s: float,
) -> None:
    """On a virtual clock the page-target wait spends exactly ``min(15.0, timeout_s)``."""
    clock = _FakeClock(max_monotonic_calls=5000)
    monkeypatch.setattr(catalyst_conftest, "time", clock)
    with _json_list_stub(lambda _poll: []) as stub:
        fake_proc, killed_groups = _install_fake_chrome(
            monkeypatch, cdp_dir=tmp_path, cdp_port=stub.port
        )
        with pytest.raises(TimeoutError, match="did not expose a page target") as exc_info:
            catalyst_conftest._run_cdp_telemetry_capture(
                chrome_bin="/fake/chrome",
                url="http://127.0.0.1:18010/",
                cdp_dir=tmp_path,
                timeout_s=timeout_s,
            )

    assert type(exc_info.value) is TimeoutError
    assert clock.sleeps == [0.05] * len(clock.sleeps)
    # One poll then one 50ms pause per iteration, until the budget is spent.
    assert stub.request_count == len(clock.sleeps)
    assert expected_budget_s <= clock.now < expected_budget_s + 0.05 + 1e-6
    _assert_fake_chrome_reaped(fake_proc, killed_groups)


def test_cdp_target_wait_returns_exit_code_when_chrome_dies_during_json_list_polling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chrome exiting mid-wait returns its exit code at once: no deadline wait, no TimeoutError."""
    polls_before_exit = 2
    with _json_list_stub(lambda _poll: []) as stub:
        fake_proc, killed_groups = _install_fake_chrome(
            monkeypatch,
            cdp_dir=tmp_path,
            cdp_port=stub.port,
            # Alive through startup and the first polls, then dead: keyed on served requests.
            exit_code=lambda: 21 if stub.request_count >= polls_before_exit else None,
            stderr_bytes=b"synthetic fatal: renderer crashed",
        )
        result = catalyst_conftest._run_cdp_telemetry_capture(
            chrome_bin="/fake/chrome",
            url="http://127.0.0.1:18010/",
            cdp_dir=tmp_path,
            timeout_s=30.0,
        )

    assert result == (21, "", (), (), (), "synthetic fatal: renderer crashed")
    assert stub.request_count == polls_before_exit
    _assert_fake_chrome_reaped(fake_proc, killed_groups)
