"""Shared fixtures, PIT constants, and headless Chrome probes for ADR-0043 E2E tests."""

from __future__ import annotations

import atexit
import base64
import contextlib
import functools
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from tests.e2e_catalyst._impl_loader import is_strict_mode
from tests.e2e_catalyst.fixtures.pit_catalyst_universe import (
    PITCatalystUniverseBundle,
    build_pit_catalyst_lake,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREWALL_CUTOFF_DATE_ISO = "2026-10-15"
PREWALL_CUTOFF_NS = (
    int(datetime(2026, 10, 15, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000 + 999_999_999
)
DEFAULT_AS_OF_NS = int(datetime(2026, 10, 14, 20, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
POSTWALL_NS = int(datetime(2026, 10, 16, 0, 0, 1, tzinfo=UTC).timestamp()) * 1_000_000_000
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
FORBIDDEN_LIVE_PORTS: tuple[int, ...] = (4001, 7496, 8798, 8796, 9223)

_RE_LIVE_KEY = re.compile(r"^AK[A-Z0-9]{16,}$")
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


@dataclass(frozen=True)
class HeadlessChromeProbeResult:
    """Rendered DOM and CDP telemetry returned by ``probe_headless_chrome``."""

    url: str
    chrome_binary: str
    returncode: int
    dom_html: str
    console_errors: tuple[str, ...]
    runtime_exceptions: tuple[str, ...]
    http_5xx_urls: tuple[str, ...]
    stderr_excerpt: str


def is_live_mode() -> bool:
    """Return True when read-only local ecosystem probes are enabled."""
    return os.environ.get("TIER0_E2E_LIVE", "0").strip() == "1"


def is_live_strict_mode() -> bool:
    """Return True when live M1-M5 portal convergence is strictly enforced."""
    return is_live_mode() and os.environ.get("TIER0_E2E_LIVE_STRICT", "0").strip() == "1"


def is_catalyst_strict_mode() -> bool:
    """Return True when M1-M5 code modules are strictly required (0 skips)."""
    return is_strict_mode()


def find_headless_chrome() -> str | None:
    """Discover a local headless Chrome/Chromium executable via PATH."""
    for candidate in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def isolated_worktree_env(
    *,
    data_root: Path | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a sanitized subprocess env prioritizing this worktree's ``src/``."""
    env: dict[str, str] = {}
    for key in (
        "HOME",
        "PATH",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USER",
        "LANG",
        "LC_ALL",
        "UV_PROJECT_ENVIRONMENT",
    ):
        if key in os.environ:
            env[key] = os.environ[key]
    for key, val in os.environ.items():
        if key.startswith(("TIER0_", "FNOX_")) and not _RE_LIVE_KEY.match(val.strip()):
            env[key] = val
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    if data_root is not None:
        env["TIER0_DATA_ROOT"] = str(data_root)
    if extra:
        env.update(extra)
    return env


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        data = sock.recv(remaining)
        if not data:
            raise EOFError("unexpected EOF reading loopback CDP websocket frame")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _ws_send_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    mask_key = os.urandom(4)
    length = len(payload)
    header = bytearray([0x81])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask_key)
    masked = bytes(byte ^ mask_key[idx % 4] for idx, byte in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _ws_recv_frame(sock: socket.socket) -> tuple[int, bytes]:
    first, second = _recv_exact(sock, 2)
    opcode = first & 0x0F
    is_masked = bool(second & 0x80)
    length = second & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", _recv_exact(sock, 2))
    elif length == 127:
        (length,) = struct.unpack("!Q", _recv_exact(sock, 8))
    mask_key = _recv_exact(sock, 4) if is_masked else b""
    payload = _recv_exact(sock, length)
    if is_masked:
        payload = bytes(byte ^ mask_key[idx % 4] for idx, byte in enumerate(payload))
    return opcode, payload


def _connect_loopback_cdp_ws(ws_url: str, timeout_s: float) -> socket.socket:
    parsed = urlparse(ws_url)
    host = parsed.hostname or "127.0.0.1"
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError(f"Refusing non-loopback CDP host: {host!r}")
    port = parsed.port
    if port is None:
        raise ValueError(f"Missing CDP port in URL: {ws_url!r}")
    path = parsed.path or "/"
    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    sock = socket.create_connection((host, port), timeout=timeout_s)
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(request.encode("ascii"))
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            sock.close()
            raise ConnectionError("CDP websocket handshake closed before headers completed")
        buf.extend(chunk)
    header_bytes = bytes(buf).split(b"\r\n\r\n", 1)[0].decode("latin-1")
    expected_accept = base64.b64encode(
        hashlib.sha1((ws_key + _WS_GUID).encode("ascii"), usedforsecurity=False).digest()
    ).decode("ascii")
    if "101" not in header_bytes.splitlines()[0] or expected_accept not in header_bytes:
        sock.close()
        raise ConnectionError(f"CDP websocket handshake rejected: {header_bytes}")
    return sock


_CHROME_ISOLATION_FLAGS: tuple[str, ...] = (
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-sync",
    "--disable-default-apps",
    "--disable-extensions",
    "--metrics-recording-only",
    "--no-first-run",
    "--no-default-browser-check",
    "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost , EXCLUDE 127.0.0.1",
)
_CDP_MERMAID_STUB_B64 = base64.b64encode(
    b"window.mermaid={initialize:function(){},"
    b"run:function(){return Promise.resolve();},"
    b"render:function(){return Promise.resolve({svg:''});}};"
).decode("ascii")
_CDP_DOM_EXPR = "document.documentElement ? document.documentElement.outerHTML : ''"


_CDP_STARTUP_MAX_ATTEMPTS = 3


class _DevToolsActivePortTimeout(TimeoutError):
    """Chrome was still running when its startup deadline expired."""


def _headless_chrome_lock_path() -> Path:
    """Return a runner/pytest-session-local lock path shared across xdist workers."""
    run_uid = os.environ.get("PYTEST_XDIST_TESTRUNUID", "").strip()
    safe_uid = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_uid) if run_uid else "default"
    return Path(tempfile.gettempdir()) / f"tier0_headless_chrome_{safe_uid}.lock"


@contextlib.contextmanager
def _headless_chrome_serial_lock() -> Generator[None]:
    """Serialize headless Chrome launches across xdist workers on the same runner."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    lock_path = _headless_chrome_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _isolated_chrome_env(attempt_dir: Path) -> dict[str, str]:
    """Build a subprocess env with isolated XDG config/cache dirs inside ``attempt_dir``."""
    xdg_config = attempt_dir / "xdg_config"
    xdg_cache = attempt_dir / "xdg_cache"
    xdg_config.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "XDG_CONFIG_HOME": str(xdg_config),
        "XDG_CACHE_HOME": str(xdg_cache),
    }


def _chrome_stderr_excerpt(path: Path) -> str:
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 500))
        return log.read(500).decode("utf-8", errors="replace")


def _run_cdp_telemetry_capture(
    *,
    chrome_bin: str,
    url: str,
    cdp_dir: Path,
    timeout_s: float,
    capture_dom: bool = True,
) -> tuple[int, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], str]:
    stderr_path = cdp_dir / "chrome.stderr"
    chrome_env = _isolated_chrome_env(cdp_dir)
    # An undrained pipe can block a noisy Chrome before it publishes the port.
    with stderr_path.open("wb") as stderr_log:
        proc = subprocess.Popen(
            [
                chrome_bin,
                *_CHROME_ISOLATION_FLAGS,
                "--remote-debugging-port=0",
                f"--user-data-dir={cdp_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr_log,
            env=chrome_env,
            start_new_session=os.name == "posix",
        )
    console_errors: list[str] = []
    runtime_exceptions: list[str] = []
    http_5xx_urls: list[str] = []
    dom_html = ""

    try:
        active_port_file = cdp_dir / "DevToolsActivePort"
        startup_timeout = min(30.0, timeout_s)
        deadline = time.monotonic() + startup_timeout
        while True:
            if (returncode := proc.poll()) is not None:
                return returncode, "", (), (), (), _chrome_stderr_excerpt(stderr_path)
            if active_port_file.is_file():
                port_lines = active_port_file.read_text(encoding="utf-8").splitlines()
                if len(port_lines) >= 2:
                    cdp_port = int(port_lines[0])
                    break
            if time.monotonic() >= deadline:
                raise _DevToolsActivePortTimeout(
                    f"Timed out waiting for Chrome DevToolsActivePort after {startup_timeout:g}s"
                )
            time.sleep(0.05)

        ws_url = ""
        target_timeout = min(15.0, float(timeout_s))
        target_deadline = time.monotonic() + target_timeout
        while time.monotonic() < target_deadline and not ws_url:
            # A Chrome that died after publishing its port never exposes a page target.
            if (returncode := proc.poll()) is not None:
                return returncode, "", (), (), (), _chrome_stderr_excerpt(stderr_path)
            conn = http.client.HTTPConnection("127.0.0.1", cdp_port, timeout=2.0)
            try:
                conn.request("GET", "/json/list")
                resp = conn.getresponse()
                targets = json.loads(resp.read().decode("utf-8"))
                for entry in targets:
                    if entry.get("type") == "page" and entry.get("webSocketDebuggerUrl"):
                        ws_url = str(entry["webSocketDebuggerUrl"])
                        break
            except (OSError, http.client.HTTPException, json.JSONDecodeError):
                # Not answering yet: fall through to the shared pause below and poll again.
                pass
            finally:
                conn.close()
            # HTTP 200 with no page target yet must pause too, never busy-spin.
            if not ws_url:
                time.sleep(0.05)

        if not ws_url:
            raise TimeoutError("Chrome CDP /json/list did not expose a page target")

        ws_sock = _connect_loopback_cdp_ws(ws_url, timeout_s=timeout_s)
        try:
            _ws_send_text(ws_sock, json.dumps({"id": 1, "method": "Runtime.enable"}))
            _ws_send_text(ws_sock, json.dumps({"id": 2, "method": "Network.enable"}))
            _ws_send_text(ws_sock, json.dumps({"id": 3, "method": "Page.enable"}))
            _ws_send_text(
                ws_sock,
                json.dumps(
                    {
                        "id": 4,
                        "method": "Fetch.enable",
                        "params": {
                            "patterns": [{"urlPattern": "http://*"}, {"urlPattern": "https://*"}]
                        },
                    }
                ),
            )
            _ws_send_text(
                ws_sock,
                json.dumps({"id": 5, "method": "Page.navigate", "params": {"url": url}}),
            )
            load_deadline = time.monotonic() + timeout_s
            loaded = False
            dom_requested = False
            next_cdp_id = 10
            dom_eval_id = 6
            ws_sock.settimeout(0.25)
            while time.monotonic() < load_deadline:
                try:
                    opcode, payload = _ws_recv_frame(ws_sock)
                except TimeoutError:
                    if loaded and (not capture_dom or dom_html):
                        break
                    continue
                except EOFError:
                    break
                if opcode == 0x8:
                    break
                if opcode != 0x1:
                    continue
                event = json.loads(payload.decode("utf-8"))
                if event.get("id") == dom_eval_id:
                    val = event.get("result", {}).get("result", {}).get("value")
                    if isinstance(val, str):
                        dom_html = val
                    if loaded:
                        break
                    continue
                method = event.get("method")
                params = event.get("params", {})
                if method == "Fetch.requestPaused":
                    req_id = params.get("requestId")
                    req_url = str((params.get("request") or {}).get("url") or "")
                    req_host = (urlparse(req_url).hostname or "").lower()
                    next_cdp_id += 1
                    if req_host in {"127.0.0.1", "localhost", "::1"}:
                        _ws_send_text(
                            ws_sock,
                            json.dumps(
                                {
                                    "id": next_cdp_id,
                                    "method": "Fetch.continueRequest",
                                    "params": {"requestId": req_id},
                                }
                            ),
                        )
                    else:
                        is_js = "mermaid" in req_url.lower() or req_url.lower().endswith(".js")
                        body_b64 = _CDP_MERMAID_STUB_B64 if "mermaid" in req_url.lower() else ""
                        ctype = "application/javascript" if is_js else "text/css"
                        _ws_send_text(
                            ws_sock,
                            json.dumps(
                                {
                                    "id": next_cdp_id,
                                    "method": "Fetch.fulfillRequest",
                                    "params": {
                                        "requestId": req_id,
                                        "responseCode": 200,
                                        "responseHeaders": [
                                            {"name": "Content-Type", "value": ctype}
                                        ],
                                        "body": body_b64,
                                    },
                                }
                            ),
                        )
                elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                    raw_args = params.get("args", [])
                    args = [str(a.get("value", a.get("description", ""))) for a in raw_args]
                    console_errors.append(" ".join(args).strip() or "console.error")
                elif method == "Runtime.exceptionThrown":
                    details = params.get("exceptionDetails", {})
                    runtime_exceptions.append(str(details.get("text", "uncaught exception")))
                elif method == "Network.responseReceived":
                    response = params.get("response", {})
                    status = int(response.get("status", 0))
                    if status >= 500:
                        http_5xx_urls.append(f"{status} {response.get('url', '')}")
                elif method == "Page.loadEventFired":
                    loaded = True
                    if capture_dom and not dom_requested:
                        dom_requested = True
                        _ws_send_text(
                            ws_sock,
                            json.dumps(
                                {
                                    "id": dom_eval_id,
                                    "method": "Runtime.evaluate",
                                    "params": {
                                        "expression": _CDP_DOM_EXPR,
                                        "returnByValue": True,
                                    },
                                }
                            ),
                        )
                        load_deadline = min(load_deadline, time.monotonic() + 2.0)
                    else:
                        load_deadline = min(load_deadline, time.monotonic() + 0.15)
        finally:
            ws_sock.close()
    except TimeoutError as exc:
        stderr_tail = _chrome_stderr_excerpt(stderr_path) or "<empty>"
        raise type(exc)(f"{exc}\nChrome stderr (tail): {stderr_tail}") from exc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        finally:
            # Chrome helpers can still write to the profile after the browser exits.
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)

    return (
        0,
        dom_html,
        tuple(console_errors),
        tuple(runtime_exceptions),
        tuple(http_5xx_urls),
        _chrome_stderr_excerpt(stderr_path),
    )


def probe_headless_chrome(
    url: str,
    *,
    user_data_dir: Path | None = None,
    timeout_s: float = 30.0,
    capture_cdp: bool = True,
    max_startup_attempts: int = _CDP_STARTUP_MAX_ATTEMPTS,
    retry_backoff_s: float = 0.25,
) -> HeadlessChromeProbeResult:
    """Render ``url`` in offline-isolated headless Chrome and collect DOM and CDP telemetry."""
    if max_startup_attempts < 1:
        raise ValueError(f"max_startup_attempts must be >= 1, got {max_startup_attempts}")
    chrome_bin = find_headless_chrome()
    if chrome_bin is None:
        raise FileNotFoundError("google-chrome/chromium binary not found on PATH")

    with tempfile.TemporaryDirectory(prefix="tier0_chrome_") as temp_dir_str:
        profile_root = user_data_dir if user_data_dir is not None else Path(temp_dir_str)
        profile_root.mkdir(parents=True, exist_ok=True)
        if capture_cdp:
            attempt_diagnostics: list[str] = []
            for attempt in range(1, max_startup_attempts + 1):
                with (
                    _headless_chrome_serial_lock(),
                    tempfile.TemporaryDirectory(
                        dir=profile_root, prefix=f"cdp_attempt{attempt}_"
                    ) as cdp_dir,
                ):
                    try:
                        result = _run_cdp_telemetry_capture(
                            chrome_bin=chrome_bin,
                            url=url,
                            cdp_dir=Path(cdp_dir),
                            timeout_s=timeout_s,
                        )
                    except _DevToolsActivePortTimeout as exc:
                        attempt_diagnostics.append(
                            f"[attempt {attempt}/{max_startup_attempts}] {exc}"
                        )
                        if attempt == max_startup_attempts:
                            details = "\n".join(attempt_diagnostics)
                            raise _DevToolsActivePortTimeout(
                                f"Chrome DevToolsActivePort timed out after "
                                f"{max_startup_attempts} attempts:\n{details}"
                            ) from exc
                    else:
                        return HeadlessChromeProbeResult(url, chrome_bin, *result)
                if retry_backoff_s > 0:
                    time.sleep(retry_backoff_s * attempt)

        with (
            _headless_chrome_serial_lock(),
            tempfile.TemporaryDirectory(dir=profile_root, prefix="dom_profile_") as dom_dir_str,
        ):
            dom_dir = Path(dom_dir_str)
            proc = subprocess.run(
                [
                    chrome_bin,
                    *_CHROME_ISOLATION_FLAGS,
                    "--virtual-time-budget=2000",
                    f"--user-data-dir={dom_dir}",
                    "--dump-dom",
                    url,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_isolated_chrome_env(dom_dir),
                timeout=timeout_s,
                check=False,
            )

    return HeadlessChromeProbeResult(
        url=url,
        chrome_binary=chrome_bin,
        returncode=proc.returncode,
        dom_html=proc.stdout,
        console_errors=(),
        runtime_exceptions=(),
        http_5xx_urls=(),
        stderr_excerpt=proc.stderr[:500],
    )


@functools.lru_cache(maxsize=1)
def build_repo_zensical_site(repo_root: Path = REPO_ROOT) -> Path:
    """Build the repository's Zensical site once per process in a cleaned temp directory."""
    zensical_bin = shutil.which("zensical")
    if zensical_bin is None:
        venv_z = Path(sys.executable).parent / "zensical"
        if venv_z.is_file():
            zensical_bin = str(venv_z)
    if zensical_bin is None:
        raise FileNotFoundError("zensical CLI must be installed in environment")

    work_dir = Path(tempfile.mkdtemp(prefix="tier0_zensical_repo_"))
    atexit.register(shutil.rmtree, work_dir, True)
    shutil.copytree(repo_root / "docs", work_dir / "docs")
    shutil.copy2(repo_root / "zensical.toml", work_dir / "zensical.toml")

    proc = subprocess.run(
        [zensical_bin, "build", "-f", "zensical.toml", "--clean", "--strict"],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"zensical build failed: {proc.stderr}\n{proc.stdout}")
    site_path = work_dir / "site"
    if not (site_path / "index.html").is_file():
        raise AssertionError(f"Built Zensical site missing index.html in {site_path}")
    return site_path


@pytest.fixture(autouse=True)
def _e2e_no_live_broker_access(no_live_broker_access: Any) -> Any:
    """Enforce no_live_broker_access for every test under tests/e2e_catalyst/."""
    return no_live_broker_access


@pytest.fixture
def catalyst_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Supply the six real feed schemas for the dashboard contracts."""
    from tests.test_catalyst_schedule import _build_m2_fixture_dir

    root = tmp_path / "catalyst-data-root"
    _build_m2_fixture_dir(root / "public-tables")
    monkeypatch.setenv("TIER0_DATA_ROOT", str(root))
    return root


@pytest.fixture
def pit_catalyst_bundle(tmp_path: Path) -> PITCatalystUniverseBundle:
    """Materialize deterministic offline PIT Parquet & JSON datasets in tmp_path."""
    return build_pit_catalyst_lake(tmp_path / "pit_lake")


@pytest.fixture
def pit_lake_dir(pit_catalyst_bundle: PITCatalystUniverseBundle) -> Path:
    """Return the directory containing materialized PIT Parquet/JSON tables."""
    return pit_catalyst_bundle.root_dir


_ZERO_SELF_INVENTION_R2_RULE_FILTER = (
    "^no-(handbuilt-plotly-chart|custom-dashboard-(client|widget|markdown)"
    "|llm-on-execution-hot-path|raw-http-socket-in-src)$"
)


@functools.lru_cache(maxsize=4)
def _cached_zero_self_invention_violations(resolved_root: Path) -> int:
    ag_bin = shutil.which("ast-grep")
    if ag_bin is None:
        venv_bin = Path(sys.executable).parent / "ast-grep"
        if venv_bin.is_file():
            ag_bin = str(venv_bin)
    if ag_bin is None:
        raise FileNotFoundError("ast-grep CLI not found on PATH or active Python bin dir")

    proc = subprocess.run(
        [
            ag_bin,
            "scan",
            "--config",
            str(resolved_root / "sgconfig.yml"),
            "--filter",
            _ZERO_SELF_INVENTION_R2_RULE_FILTER,
            "--json=compact",
            str(resolved_root / "src"),
            str(resolved_root / "scripts"),
        ],
        cwd=str(resolved_root),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    raw = proc.stdout.strip()
    matches: list[Any] = []
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                matches = parsed
        except json.JSONDecodeError:
            matches = [line for line in raw.splitlines() if line.strip()]
    if proc.returncode != 0 and not matches:
        return max(1, proc.returncode)
    return len(matches)


def count_zero_self_invention_violations(repo_root: Path = REPO_ROOT) -> int:
    """Run dashboard/hot-path zero-self-invention ast-grep rules over src & scripts (memoized)."""
    return _cached_zero_self_invention_violations(repo_root.resolve())


def parse_prometheus_metric_names(prom_text: str) -> tuple[str, ...]:
    """Extract emitted Prometheus metric names from exposition text."""
    names: set[str] = set()
    for line in prom_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        metric_token = stripped.split("{", 1)[0].split(None, 1)[0].strip()
        if metric_token:
            names.add(metric_token)
    return tuple(sorted(names))


def extract_grafana_panel_metrics(dashboard_path: Path) -> tuple[str, ...]:
    """Parse Grafana dashboard JSON panels recursively and extract referenced tier0_* metrics."""
    doc = json.loads(dashboard_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    metric_re = re.compile(r"\btier0_[A-Za-z0-9_]+\b")

    def _walk_panels(panels: Any) -> None:
        if not isinstance(panels, list):
            return
        for panel in panels:
            if not isinstance(panel, dict):
                continue
            for target in panel.get("targets") or ():
                if isinstance(target, dict) and isinstance(target.get("expr"), str):
                    found.update(metric_re.findall(target["expr"]))
            if "panels" in panel:
                _walk_panels(panel.get("panels"))

    if isinstance(doc, dict):
        top_panels = doc.get("panels")
        if isinstance(top_panels, list):
            _walk_panels(top_panels)
        dashboard_obj = doc.get("dashboard")
        if isinstance(dashboard_obj, dict):
            _walk_panels(dashboard_obj.get("panels"))
    return tuple(sorted(found))


def _resolve_finos_plugin_version_dir(base_dir: Path) -> Path | None:
    if (base_dir / "plugin.json").is_file():
        return base_dir
    if not base_dir.is_dir():
        return None
    candidates = sorted(
        (p for p in base_dir.iterdir() if p.is_dir() and (p / "plugin.json").is_file()),
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def load_finos_catalyst_plugin_evidence(
    *,
    strict_live: bool = False,
) -> tuple[dict[str, Any] | None, str, Path | None]:
    """Locate external FINOS catalyst plugin manifest + JS source and verify plugin_check digest."""
    explicit_dir = os.environ.get("TIER0_FINOS_PLUGIN_DIR", "").strip()
    data_root = Path(os.environ.get("TIER0_DATA_ROOT", "/mnt/z/sota-data"))
    plugins_root = data_root / "finos-workspace" / "widget-plugins"

    version_dir: Path | None = None
    if explicit_dir:
        version_dir = _resolve_finos_plugin_version_dir(Path(explicit_dir))
        if version_dir is None:
            raise FileNotFoundError(
                f"TIER0_FINOS_PLUGIN_DIR={explicit_dir!r} does not contain plugin.json"
            )
    elif plugins_root.is_dir():
        for plugin_dir in sorted(plugins_root.iterdir()):
            if plugin_dir.is_dir() and "catalyst" in plugin_dir.name.lower():
                version_dir = _resolve_finos_plugin_version_dir(plugin_dir)
                if version_dir is not None:
                    break

    if version_dir is None:
        if strict_live:
            raise FileNotFoundError(
                "Live strict mode requires external FINOS catalyst plugin directory "
                "(set TIER0_FINOS_PLUGIN_DIR or deploy catalyst plugin under "
                "finos-workspace/widget-plugins)"
            )
        return None, "", None

    manifest = json.loads((version_dir / "plugin.json").read_text(encoding="utf-8"))
    entry_rel = str((manifest.get("entry") or {}).get("module") or "entry.js")
    entry_path = version_dir / entry_rel
    if not entry_path.is_file():
        raise FileNotFoundError(f"FINOS catalyst plugin missing entrypoint: {entry_path}")
    js_source = entry_path.read_text(encoding="utf-8")

    backend_dir = data_root / "finos-workspace" / "backend-api" / "backend"
    plugin_check_py = backend_dir / "scripts" / "plugin_check.py"
    raw_checksum = manifest.get("checksum")
    if not isinstance(raw_checksum, str) or not raw_checksum.strip().startswith("sha256-"):
        raise AssertionError(
            f"FINOS plugin.json in {version_dir} missing valid 'sha256-' checksum: {raw_checksum!r}"
        )
    declared_checksum = raw_checksum.strip()
    file_hashes: dict[str, str] = {}
    for item in sorted(version_dir.rglob("*")):
        if item.is_file() and not item.is_symlink():
            rel = item.relative_to(version_dir).as_posix()
            if rel != "plugin.json":
                file_hashes[rel] = hashlib.sha256(item.read_bytes()).hexdigest()
    listing = b"".join(f"{p}\0{file_hashes[p]}\n".encode() for p in sorted(file_hashes))
    computed = "sha256-" + base64.urlsafe_b64encode(
        hashlib.sha256(listing).digest()
    ).decode().rstrip("=")
    assert declared_checksum == computed, (
        f"FINOS plugin checksum mismatch in {version_dir}: "
        f"declared={declared_checksum} computed={computed}"
    )
    if plugin_check_py.is_file():
        env = isolated_worktree_env(extra={"PYTHONPATH": str(backend_dir)})
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.plugin_check", "--digest", str(version_dir)],
            cwd=str(backend_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            expected_line = f"checksum {declared_checksum}"
            assert expected_line in proc.stdout, (
                f"plugin_check --digest mismatch for {version_dir}: {proc.stdout}"
            )
        elif "ModuleNotFoundError" not in proc.stderr:
            raise AssertionError(
                f"plugin_check --digest failed for {version_dir}: {proc.stderr or proc.stdout}"
            )
    return manifest, js_source, version_dir


def normalize_openbb_widget_specs(raw_widgets: Any) -> list[dict[str, Any]]:
    """Normalize list or dict OpenBB widgets.json specs into a sequence of widget dicts."""
    if isinstance(raw_widgets, Mapping):
        normalized: list[dict[str, Any]] = []
        for widget_id, spec in raw_widgets.items():
            if isinstance(spec, Mapping):
                item = dict(spec)
                item.setdefault("widgetId", str(widget_id))
                normalized.append(item)
        return normalized
    if isinstance(raw_widgets, (list, tuple)):
        return [dict(item) for item in raw_widgets if isinstance(item, Mapping)]
    return []
