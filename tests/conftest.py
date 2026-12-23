"""Offline test state is local to each test; the live-access guard is opt-in."""

from __future__ import annotations

import atexit
import ipaddress
import os
import re
import shutil
import socket
import tempfile
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Collection imports discovery before fixtures run. Give each process (including
# every xdist worker) private roots for defaults captured at import time.
_collection_dir = tempfile.TemporaryDirectory(prefix="noesis-collection-")
atexit.register(_collection_dir.cleanup)
_root = Path(_collection_dir.name)
_home = _root / "home"
_home.mkdir(mode=0o700)
(_home / "run").mkdir(mode=0o700)
# Keep installed mise tools discoverable after replacing HOME and XDG_DATA_HOME.
if "MISE_DATA_DIR" not in os.environ:
    _mise_dir = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "mise"
    if _mise_dir.is_dir():
        os.environ["MISE_DATA_DIR"] = str(_mise_dir)
if "MISE_DATA_DIR" in os.environ or shutil.which("mise"):
    # Shims walk up from the checkout even when HOME is isolated (including in xdist).
    _checkout = Path(__file__).resolve().parents[1]
    _mise_home = Path.home()
    if os.name == "posix" and not _checkout.is_relative_to(_mise_home):
        import pwd

        _mise_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    _trusted = [_checkout / "mise.toml"]
    if _checkout.is_relative_to(_mise_home):
        _config = _mise_home / ".config/mise"
        _trusted.extend([_config / "config.toml", *_config.glob("conf.d/*.toml")])
    os.environ.update(
        MISE_OFFLINE="1",
        MISE_AUTO_INSTALL="0",
        MISE_TRUSTED_CONFIG_PATHS=os.pathsep.join(str(p) for p in _trusted if p.is_file()),
    )
NO_MLFLOW_SERVER_URI = "http://127.0.0.1:9"
os.environ.update(
    HOME=str(_home),
    XDG_CONFIG_HOME=str(_home / ".config"),
    XDG_DATA_HOME=str(_home / ".local" / "share"),
    XDG_STATE_HOME=str(_home / ".local" / "state"),
    XDG_CACHE_HOME=str(_home / ".cache"),
    XDG_RUNTIME_DIR=str(_home / "run"),
    XDG_CONFIG_DIRS=str(_home / ".config"),
    XDG_DATA_DIRS=str(_home / ".local" / "share"),
    TIER0_DATA_ROOT=str(_root / "data"),
    SOTA_DATA_ROOT=str(_root / "data"),
    TIER0_MARKET_DATA_ROOT=str(_root / "data" / "prewall-lake"),
    TIER0_STATE_ROOT=str(_root / "state"),
    INSPECT_LOG_DIR=str(_root / "inspect-logs"),
    MLFLOW_TRACKING_URI=NO_MLFLOW_SERVER_URI,
)
for _name in (
    "TIER0_REPO_ROOT",
    "TIER0_PROD_REPO",
    "TIER0_MANIFEST_DIR",
    "TIER0_LIVE_MANIFEST_DIR",
    "TIER0_OPTUNA_STORAGE",
    "TIER0_OPTUNA_STORAGE_URL",
    "TIER0_CALIBRATION_PIN_PATH",
    "TIER0_MOUNTINFO_PATH",
    "RUNTIME_DIRECTORY",
    "CACHE_DIRECTORY",
    "DUCKDB_TEMP_DIRECTORY",
):
    os.environ.pop(_name, None)
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import pytest  # noqa: E402

# A live Alpaca key id: "AK" followed by 16 or more upper-case alphanumerics.
_LIVE_KEY_PATTERN = re.compile(r"AK[A-Z0-9]{16,}")
_LOOPBACK_NAMES = frozenset({"localhost", "localhost.", "ip6-localhost", "ip6-loopback"})


class NonLoopbackConnectBlockedError(ConnectionError):
    """Raised instead of opening a socket to a non-loopback address."""


@dataclass
class LiveBrokerAccessGuard:
    """What ``no_live_broker_access`` yields: its findings, for tests that assert on them."""

    blocked_connects: list[str] = field(default_factory=list)

    @staticmethod
    def live_key_env_names(env: Mapping[str, str] | None = None) -> list[str]:
        """Names (never values) of environment variables holding a live-looking Alpaca key."""
        source = os.environ if env is None else env
        return sorted(
            name for name, value in source.items() if _LIVE_KEY_PATTERN.match(str(value).strip())
        )

    @staticmethod
    def is_loopback(address: Any) -> bool:
        """True for loopback INET/INET6 addresses and for non-network (e.g. UNIX) sockets."""
        if not isinstance(address, tuple) or not address:
            return True
        host = address[0]
        if isinstance(host, (bytes, bytearray)):
            host = host.decode("ascii", "replace")
        text = str(host).strip().lower()
        if text in _LOOPBACK_NAMES:
            return True
        try:
            return ipaddress.ip_address(text.split("%", 1)[0]).is_loopback
        except ValueError:
            return False

    def refuse(self, address: Any) -> NonLoopbackConnectBlockedError:
        self.blocked_connects.append(repr(address))
        return NonLoopbackConnectBlockedError(
            f"no_live_broker_access blocked a non-loopback socket connect to {address!r}"
        )


@pytest.fixture
def no_live_broker_access(monkeypatch: pytest.MonkeyPatch) -> Iterator[LiveBrokerAccessGuard]:
    """Fail the test on a live-looking Alpaca key in the environment or any off-host connect.

    * Setup and teardown both fail the test when an environment value starts with ``AK``
      followed by 16+ upper-case alphanumerics (only variable names are reported).
    * ``socket.socket.connect`` / ``connect_ex`` raise ``NonLoopbackConnectBlockedError`` for any
      non-loopback address, before a packet is sent. An attempt that the code under test swallows
      still fails the test at teardown. A test that provokes a block on purpose acknowledges it
      with ``guard.blocked_connects.clear()``.

    Opt in per test or per module (``pytestmark = pytest.mark.usefixtures(...)``); not autouse.
    It is function-scoped, so a Hypothesis ``@given`` test that uses it needs
    ``suppress_health_check=[HealthCheck.function_scoped_fixture]``. The guard sits on the socket
    object, which covers ``requests``/``urllib3``, ``ssl`` and asyncio's selector event loop; it
    does not see asyncio's Windows proactor loop, which connects below the socket object.
    """
    guard = LiveBrokerAccessGuard()
    if names := guard.live_key_env_names():
        pytest.fail(f"live-looking Alpaca key in environment variable(s): {', '.join(names)}")

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded_connect(self: socket.socket, address: Any, /) -> None:
        if not guard.is_loopback(address):
            raise guard.refuse(address)
        real_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any, /) -> int:
        if not guard.is_loopback(address):
            raise guard.refuse(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    yield guard
    if names := guard.live_key_env_names():
        pytest.fail(f"live-looking Alpaca key in environment variable(s): {', '.join(names)}")
    if guard.blocked_connects:
        pytest.fail(
            "non-loopback socket connect attempted: " + ", ".join(guard.blocked_connects),
        )


def join_last_closes() -> None:
    """Wait for the scanner's background SIP answers. A scan itself never does."""
    for thread in threading.enumerate():
        if thread.name.startswith("last-close"):
            thread.join(10)
            assert not thread.is_alive()


@pytest.fixture
def last_closes_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt in for a scan between 20:00 and 21:00 New York whose fakes answer at once.

    A real request gives the background answers a head start. An instant fake does not, so
    without this the test would depend on which thread runs first.
    """
    from tier0_sota.live.scanner import ExtremeMoverScanner

    request = ExtremeMoverScanner._request_last_closes

    def answered(self: ExtremeMoverScanner, *args: Any) -> None:
        request(self, *args)
        join_last_closes()

    monkeypatch.setattr(ExtremeMoverScanner, "_request_last_closes", answered)


@pytest.fixture(autouse=True)
def _isolate_workstation_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never share the workstation's data root, state root, Optuna DB or DuckDB spill directory.

    A session on the workstation inherits ``TIER0_DATA_ROOT``, ``SOTA_DATA_ROOT``,
    ``TIER0_MARKET_DATA_ROOT``, ``TIER0_STATE_ROOT``, ``INSPECT_LOG_DIR`` and
    ``MLFLOW_TRACKING_URI`` with the workstation's values. Every test gets its own data root,
    state root and Inspect log folder, so a path resolved during a test (the default Optuna
    store under the state root, for one) stays inside the test's temporary folder, and a
    tracking address at which no server listens. Import-time defaults use the temporary
    collection directory above.
    """
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "data-root"))
    # ``SOTA_DATA_ROOT`` is a second name the workstation session exports for its data root;
    # no Python here reads it today. The state root holds the Optuna store and the logs.
    monkeypatch.setenv("SOTA_DATA_ROOT", str(tmp_path / "data-root"))
    monkeypatch.setenv("TIER0_STATE_ROOT", str(tmp_path / "state-root"))
    # Inspect writes its logs here when a caller names no folder of its own.
    monkeypatch.setenv("INSPECT_LOG_DIR", str(tmp_path / "inspect-logs"))
    # Unset, the code falls back to the workstation's own tracking server, so the name is set.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", NO_MLFLOW_SERVER_URI)
    # A workstation market-root override would otherwise outrank this test's data root.
    monkeypatch.delenv("TIER0_MARKET_DATA_ROOT", raising=False)
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE", raising=False)
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE_URL", raising=False)
    # Let DuckDB derive a private .tmp path from each file-backed database.
    monkeypatch.delenv("DUCKDB_TEMP_DIRECTORY", raising=False)


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Isolate MLflow's SQLite metadata, cwd-relative artifacts and process-wide fluent state."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    # Exercise the explicit tracking URI, not an inherited default. Record even initially
    # absent keys because MLflow exports both values for subprocesses.
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr("mlflow.tracking._tracking_service.utils._tracking_uri", None)
    monkeypatch.setattr("mlflow.tracking.fluent._active_experiment_id", None)
    return uri


# --- Item 827: shared fixtures for the two funded Google jobs -------------------------------
#
# Every refusal test starts from a state in which the job WOULD run: an opened pool ledger, the
# pool label, a dummy key and none of the variables that would select another key. A test then
# breaks exactly one thing, so it cannot pass because some earlier refusal fired first. The parts
# are in tests/item827_support.py.


@pytest.fixture
def funded_google_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A valid opened pool ledger in this test's data root, the label and a dummy Gemini key."""
    from datetime import UTC, datetime
    from decimal import Decimal

    from evals.banked_api_pool_ledger import PoolLedger
    from tests import item827_support as support

    monkeypatch.setenv("TIER0_BANKED_API_POOL_LABEL", support.POOL_FIXTURE_LABEL)
    monkeypatch.setenv("GEMINI_API_KEY", support.POOL_FIXTURE_GEMINI_KEY)
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    for name in (*support.POOL_FIXTURE_FORBIDDEN_ENV, *support.POOL_FIXTURE_FLOOR_ENV):
        monkeypatch.delenv(name, raising=False)
    now = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    ledger = PoolLedger.from_env()
    ledger.open(
        month_to_date_spend_usd=Decimal(support.POOL_FIXTURE_OPENING_USD),
        reason="fixture: spend recorded before the ledger was opened",
        now=now,
    )
    return support.FundedGooglePool(
        ledger=ledger, data_root=Path(os.environ["TIER0_DATA_ROOT"]), label=ledger.pool, now=now
    )


@pytest.fixture
def fake_promptfoo(tmp_path: Path) -> Any:
    """A fake promptfoo binary serving a three-case funded Google suite, all rows passing.

    It answers `--version`, honours `--filter-range`, logs each invocation with its argv,
    environment and working directory, and writes one result row per selected case.
    """
    from tests import item827_support as support

    return support.install_fake_promptfoo(tmp_path)
