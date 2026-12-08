"""Unit and fault-injection tests for the shared headless Chrome CDP probe helper."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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
