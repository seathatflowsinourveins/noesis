"""The shared fixture keeps every workstation root name inside the test's own folder.

A session on the workstation inherits six names with the workstation's values:
``TIER0_DATA_ROOT``, ``SOTA_DATA_ROOT``, ``TIER0_MARKET_DATA_ROOT``, ``TIER0_STATE_ROOT``,
``INSPECT_LOG_DIR`` and ``MLFLOW_TRACKING_URI``. A test that resolved one of the folders
outside its temporary folder would read or write the workstation's files (two did: the
default Optuna store under the state root), and one that kept the tracking address could log
to the workstation's server. These tests fail if the shared fixture in ``conftest`` ever stops
covering one of the six.
"""

from __future__ import annotations

import os
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from evals import tier0_inspect_eval
from scripts import (
    run_compounding_reflection,
    run_early_mover_compounding,
    run_nonstop_compounding_loop,
)

from tier0_sota import definitions

# The folders the fixture points at the test's folder; the market data root it removes.
_REDIRECTED = ("TIER0_DATA_ROOT", "SOTA_DATA_ROOT", "TIER0_STATE_ROOT", "INSPECT_LOG_DIR")
_REMOVED = "TIER0_MARKET_DATA_ROOT"
_TRACKING = "MLFLOW_TRACKING_URI"
# What the code falls back to when the tracking name is unset: the workstation's own server.
_WORKSTATION_TRACKING_SERVERS = frozenset(
    {
        definitions._DEFAULT_OFF_HOT_PATH_MLFLOW_URI,
        run_nonstop_compounding_loop.DEFAULT_MLFLOW_TRACKING_URI,
        tier0_inspect_eval.DEFAULT_LIVE_MLFLOW_TRACKING_URI,
    }
)


@pytest.fixture(scope="module", autouse=True)
def _a_workstation_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Every test here starts as a workstation session does: all six names set elsewhere.

    It is set up before the shared fixture of each test, so the tests below see what that
    fixture makes of an inherited value, on a machine that sets none of the names as well.
    """
    workstation = tmp_path_factory.mktemp("workstation")
    with pytest.MonkeyPatch.context() as session:
        for name in (*_REDIRECTED, _REMOVED):
            session.setenv(name, str(workstation / name.lower()))
        session.setenv(_TRACKING, definitions._DEFAULT_OFF_HOT_PATH_MLFLOW_URI)
        yield workstation


def _names_outside(own_folder: Path) -> list[str]:
    """The names that do not resolve inside ``own_folder``, or reach a workstation server."""
    own = own_folder.resolve()
    outside = [
        name
        for name in _REDIRECTED
        if not (raw := os.environ.get(name, "").strip())
        or not Path(raw).resolve().is_relative_to(own)
    ]
    # The market data root is worked out from the data root unless this name overrides it.
    if (raw := os.environ.get(_REMOVED, "").strip()) and not Path(raw).resolve().is_relative_to(
        own
    ):
        outside.append(_REMOVED)
    # Unset, the tracking address is the workstation's server.
    tracking = os.environ.get(_TRACKING, "").strip().rstrip("/")
    if not tracking or tracking in _WORKSTATION_TRACKING_SERVERS:
        outside.append(_TRACKING)
    return outside


def test_every_root_name_resolves_inside_the_tests_own_temporary_folder(
    tmp_path: Path, no_live_broker_access: object, pytestconfig: pytest.Config
) -> None:
    # Collecting nested suites must not import the root conftest a second time.
    root = pytestconfig.pluginmanager.get_plugin(
        str(Path(__file__).with_name("conftest.py").resolve())
    )
    assert root is not None and type(no_live_broker_access) is root.LiveBrokerAccessGuard
    assert Path.home() == root._home
    assert sys.modules.get("tests.conftest", root) is root
    assert _names_outside(tmp_path) == []
    assert _REMOVED not in os.environ
    assert os.environ["SOTA_DATA_ROOT"] == os.environ["TIER0_DATA_ROOT"]
    # What the code resolves from them during a test is inside the folder as well.
    own = tmp_path.resolve()
    assert definitions._resolve_data_root().resolve().is_relative_to(own)
    state_root = Path(os.environ["TIER0_STATE_ROOT"])
    for script in (run_compounding_reflection, run_early_mover_compounding):
        assert script._resolve_state_root() == state_root
    # The default Optuna store of a run on the canonical manifest folder: under the state
    # root, which the reflection creates when it asks.
    store = run_compounding_reflection._default_optuna_db(
        tmp_path / "data-root" / "manifests", False
    )
    assert store == state_root / "mlflow" / "optuna.db"
    assert (
        run_early_mover_compounding._default_optuna_db(tmp_path / "data-root" / "manifests", False)
        == store
    )
    assert store.resolve().is_relative_to(own)
    # The reflection's Inspect logs: the state root holds no log folder yet, so they go
    # beside the manifests, inside this test's folder either way.
    logs = run_compounding_reflection._default_inspect_log_dir(
        tmp_path / "data-root" / "manifests", False
    )
    assert logs.resolve().is_relative_to(own)


def test_the_tracking_address_of_a_test_is_one_where_no_server_listens() -> None:
    address = os.environ[_TRACKING]
    assert address not in _WORKSTATION_TRACKING_SERVERS
    # The resolvers hand out the fixture's address, not their workstation default.
    assert definitions._resolve_off_hot_path_mlflow_uri() == address
    assert tier0_inspect_eval.resolve_live_mlflow_tracking_uri() == address
    parts = urlsplit(address)
    assert parts.scheme == "http"
    assert parts.hostname == "127.0.0.1"
    assert parts.port is not None
    with pytest.raises(OSError), socket.create_connection((parts.hostname, parts.port), timeout=2):
        pass


@pytest.mark.parametrize("name", [*_REDIRECTED, _REMOVED])
def test_a_root_name_outside_the_tests_folder_is_named(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    # The check above is not empty: each of the folders is caught when it points elsewhere.
    elsewhere = tmp_path_factory.mktemp("another-root")
    monkeypatch.setenv(name, str(elsewhere))
    assert _names_outside(tmp_path) == [name]
    # A path that only begins inside the folder and leaves it again is elsewhere too.
    monkeypatch.setenv(name, str(tmp_path / ".." / elsewhere.name))
    assert _names_outside(tmp_path) == [name]


@pytest.mark.parametrize("name", [*_REDIRECTED, _TRACKING])
def test_a_name_that_is_not_set_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Unset, the code falls back to a folder under the home folder, and for the tracking
    # address to the workstation's server: that is outside too.
    monkeypatch.delenv(name)
    assert _names_outside(tmp_path) == [name]


@pytest.mark.parametrize("server", sorted(_WORKSTATION_TRACKING_SERVERS))
def test_a_tracking_address_at_the_workstations_server_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: str
) -> None:
    monkeypatch.setenv(_TRACKING, server + "/")
    assert _names_outside(tmp_path) == [_TRACKING]


def test_an_unset_state_root_would_resolve_to_the_home_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why the fixture sets the state root and never removes it.

    With the name unset the scripts fall back to ``tier0-sota-state`` under the home folder,
    and their default Optuna store goes with it. Only the root is resolved here: asking for
    the store would create its folder there.
    """
    monkeypatch.delenv("TIER0_STATE_ROOT")
    home_default = Path.home() / "tier0-sota-state"
    for script in (run_compounding_reflection, run_early_mover_compounding):
        assert script._resolve_state_root() == home_default
        assert not script._resolve_state_root().resolve().is_relative_to(tmp_path.resolve())
        # A run on a manifest folder of its own keeps its store beside that folder instead.
        own = script._default_optuna_db(tmp_path / "custom", True)
        assert own == tmp_path / "custom" / "state" / "optuna.db"
    assert _names_outside(tmp_path) == ["TIER0_STATE_ROOT"]


def test_an_unset_tracking_address_would_resolve_to_the_workstations_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Why the fixture sets the tracking address and never removes it.
    monkeypatch.delenv(_TRACKING)
    assert definitions._resolve_off_hot_path_mlflow_uri() in _WORKSTATION_TRACKING_SERVERS
    assert tier0_inspect_eval.resolve_live_mlflow_tracking_uri() in _WORKSTATION_TRACKING_SERVERS
