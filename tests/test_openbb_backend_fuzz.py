"""Random requests from Schemathesis: no HTTP route of the workspace API may fail with a 5xx.

Schemathesis changes Hypothesis for the whole process, and other property tests in that process find
less. So it has a dependency group of its own. Without it this module is skipped. CI runs:

    uv run --frozen --isolated --group api-fuzz python -m pytest -p no:xdist \
        tests/test_openbb_backend_fuzz.py
"""

from __future__ import annotations

import socket
from pathlib import Path
from unittest.mock import Mock

import pytest
from hypothesis import settings

from tier0_sota.live import execution
from tier0_sota.openbb_backend import main

schemathesis = pytest.importorskip("schemathesis")

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


@pytest.fixture
def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> schemathesis.BaseSchema:
    for name in ("MANIFEST_DIR", "LIVE_MANIFEST_DIR", "TEARSHEETS_DIR", "TV_PACK_DIR"):
        monkeypatch.setattr(main, name, tmp_path)
    # On a workstation this names a real file outside these folders.
    monkeypatch.delenv("TIER0_WSL_ALERT_LEDGER_DB", raising=False)
    # Some routes ask MLflow, Optuna or Prometheus on this machine: refuse these calls as well.
    monkeypatch.setattr(socket, "getaddrinfo", Mock(side_effect=ConnectionRefusedError("offline")))
    submit = Mock(side_effect=AssertionError("a random request reached the order function"))
    monkeypatch.setattr(execution, "submit_confirmed_tv_preset_paper", submit)
    return schemathesis.openapi.from_asgi("/openapi.json", main.app)


schema = schemathesis.pytest.from_fixture("api")


@schema.parametrize()
@settings(deadline=None, derandomize=True)  # the same code gets the same requests
def test_no_route_fails_with_a_server_error(case: schemathesis.Case) -> None:
    case.call_and_validate(checks=[schemathesis.checks.not_a_server_error])
