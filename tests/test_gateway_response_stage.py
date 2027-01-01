"""Synthetic status then body interruption. No server, socket, child, service or artifact."""

import json
import urllib.error

import pytest
from scripts import orca_account_failover as f

from test_grand_reset_kit import _r4_codex_sooner_alternate_payload
from test_multi_runtime_convergence import _FakeHttpResponse

MARK = "fixture-value-only"


@pytest.mark.parametrize("path", ["/health", "/v1/models"])
@pytest.mark.parametrize("fault", [TimeoutError, ConnectionResetError])
def test_bifrost_interruption_preserves_native_selection(monkeypatch, path, fault):
    now = 1_800_000_000_000
    origin = "http://127.0.0.1:20129"
    calls = []
    native = []

    def account(args):
        native.append(args)
        return _r4_codex_sooner_alternate_payload(now)

    class Interrupted(_FakeHttpResponse):
        def read(self, size=-1):
            # Even a complete JSON prefix cannot be used before a clean end of body.
            data = super().read(size)
            if not data:
                raise urllib.error.URLError(fault(MARK))
            return data

    def reply(req, *, timeout):
        assert req.get_method() == "GET" and timeout == 3.0
        calls.append(req.full_url)
        if req.full_url == origin + path:
            body = (
                b'{"status":"ok"}'
                if path == "/health"
                else b'{"object":"list","data":[{"id":"ollama/local","owned_by":"ollama"}]}'
            )
            return Interrupted(body, status=206)
        return _FakeHttpResponse(b'{"status":"ok"}')

    monkeypatch.setattr(f, "_run_orca_json", account)
    monkeypatch.setattr(f, "_gateway_open", reply)
    control = f.run_failover_check(agents=["codex"], probe_gateway=False, now_ms=now)
    report = f.run_failover_check(agents=["codex"], gateway_base_url=origin, now_ms=now)
    assert native == [["account", "list"]] * 2
    assert report["agents"] == control["agents"]
    assert report["agents"]["codex"]["recommended_target"] == "second"
    assert calls == [origin + "/health"] + ([origin + path] if path == "/v1/models" else [])
    gateway = report["gateway"]
    assert gateway == report["omniroute"]
    assert gateway["http_status"] == 206
    assert gateway["health_http_status"] == (206 if path == "/health" else 200)
    assert gateway["health_endpoint_ok"] is (path != "/health")
    assert gateway["reachable"] is True and gateway["healthy"] is False
    assert gateway["error"] == ("body_timeout" if fault is TimeoutError else "body_read_failed")
    assert gateway["eligible_providers"] == [] and gateway["total_models"] == 0
    assert MARK not in json.dumps(gateway) and "ollama/local" not in json.dumps(gateway)


def test_request_without_an_answer_in_time(monkeypatch):
    def reply(req, *, timeout):
        assert req.header_items() == [("Accept", "application/json")]
        raise TimeoutError(MARK)

    monkeypatch.setattr(f, "_gateway_open", reply)
    gateway = f.probe_bifrost_health("https://[::1]:20129/")
    assert gateway["base_url"] == "https://[::1]:20129" and gateway["http_status"] is None
    assert gateway["error"] == "request_timeout" and gateway["reachable"] is False
    assert MARK not in json.dumps(gateway)
