"""Synthetic status then body interruption. No server, socket, child, service or artifact."""

import io
import json
import urllib.error
from contextlib import redirect_stdout
from datetime import datetime
from http.client import HTTPResponse

import pytest
from scripts import orca_account_failover as f
from scripts import run_multi_runtime_convergence as c

from test_grand_reset_kit import _r4_codex_sooner_alternate_payload
from test_multi_runtime_convergence import _FakeHttpResponse

MARK = "fixture-value-only"
START = "2024-02-08T12:00:00+00:00"


class Frozen(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.fromisoformat(START).astimezone(tz)


def observe(stage, fault, js):
    # Construct a real HTTPResponse on a BytesIO file with parsed header fields.
    # The first five body octets are supplied only in the mid-read arms.
    events = []
    calls = []
    reports = []

    class Body(io.BytesIO):
        def read(self, size=-1):
            assert size > 0
            if stage in ("headers", "part") and (stage == "headers" or "five" in events):
                events.append("body_error")
                raise fault(MARK)
            if stage == "part":
                events.append("five")
                return super().read(5)
            return super().read(size)

    class Input:
        def makefile(self, mode):
            assert mode == "rb"
            return Body(
                b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\n\r\n"
                + (b'{"sta' if stage == "short" else b'{"status":"ok"}')
            )

    def reply(req, *, timeout):
        assert req.get_method() == "GET" and timeout == 3.0
        calls.append(req.full_url)
        if stage == "open":
            events.append("open_error")
            raise fault(MARK)
        r = HTTPResponse(Input())  # ty: ignore[invalid-argument-type]
        r.begin()
        assert r.status == 200
        events.append("200")
        return r

    def record(**kw):
        result = run(**kw)
        reports.append(result)
        return result

    run = c.run_convergence_audit
    with pytest.MonkeyPatch.context() as m:
        m.setattr(c, "datetime", Frozen)
        m.setenv("INVOCATION_ID", "2" * 32)
        for k in (
            "OMNIROUTE_BASE_URL",
            "BIFROST_BASE_URL",
            "NOESIS_GATEWAY_BASE_URL",
            "GATEWAY_BASE_URL",
        ):
            m.delenv(k, raising=False)
        m.setattr(
            c,
            "run_repo_parity_audit",
            lambda *a, **kw: {
                "ok": True,
                "errors": [],
                "checks": {
                    "ssot_and_byte_budget": {"agents_md_bytes": 12},
                    "mcp_parity_6x6": {"parity_count": "6/6"},
                },
            },
        )
        for name in (
            "probe_xerj_version_parity",
            "probe_pi_project_trust",
            "probe_omp_mcp_portability",
            "probe_agy_cli_parity",
            "_probe_orca_runtime",
            "_probe_cli_version",
            "_probe_user_scope_harnesses",
        ):
            m.setattr(c, name, lambda *a, **kw: {"parity_ok": True})
        m.setattr(c, "_atomic_write_json", lambda *a, **kw: pytest.fail("write"))
        m.setattr(f, "_gateway_open", reply)
        m.setattr(c, "run_convergence_audit", record)
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert c.main(["--output", ""] + (["--json"] if js else [])) == 0
    (report,) = reports
    assert report["verdict"] == "PASS" and report["open_gaps_count"] == 0
    assert (
        events
        == {
            "open": ["open_error"],
            "headers": ["200", "body_error"],
            "part": ["200", "five", "body_error"],
            "short": ["200"],
            "whole": ["200"],
        }[stage]
    )
    value = buf.getvalue()
    probe = report["host_probes"]["omniroute"]
    assert probe["availability_scope"] == "router_liveness"
    assert calls == ["http://127.0.0.1:20128/api/health"]
    assert MARK not in value and MARK not in json.dumps(probe)
    if stage != "whole":
        assert probe["healthy"] is False and probe["error"]
    expected = {"open": "unreachable", "whole": "ok"}.get(stage, "unhealthy")
    if js:
        hosts = json.loads(value)["host_probes"]
        assert hosts["omniroute_reachable"] is probe["reachable"]
        assert hosts["omniroute_result"] == expected
        assert hosts["omniroute_http_status"] == probe["http_status"]
        assert hosts["omniroute_transport_error"] == probe["error"]
    else:
        assert f"result={expected})" in value
        assert f"omniroute_http_status={probe['http_status']}" in value
        assert f"omniroute_transport_error={probe['error']}" in value
    return (
        probe["http_status"],
        probe["reachable"],
        probe["healthy"],
        probe["error"],
    ), value


@pytest.mark.parametrize("js", [False, True])
@pytest.mark.parametrize("fault", [TimeoutError, ConnectionResetError])
@pytest.mark.parametrize("stage", ["headers", "part"])
def test_preserve_received_status(js, fault, stage):
    (status, reached, healthy, error), _ = observe(stage, fault, js)
    assert (status, reached, healthy) == (200, True, False)
    assert error == ("body_timeout" if fault is TimeoutError else "body_read_failed")


@pytest.mark.parametrize("js", [False, True])
@pytest.mark.parametrize("fault", [TimeoutError, ConnectionResetError])
@pytest.mark.parametrize("stage", ["headers", "part"])
def test_no_response_is_distinct(js, fault, stage):
    a = observe("open", fault, js)
    b = observe(stage, fault, js)
    assert b[1] != a[1]


@pytest.mark.parametrize("js", [False, True])
@pytest.mark.parametrize("fault", [TimeoutError, ConnectionResetError])
def test_no_headers(js, fault):
    (status, reached, healthy, error), _ = observe("open", fault, js)
    assert status is None and reached is False and healthy is False
    assert error == ("request_timeout" if fault is TimeoutError else "connection_failed")


@pytest.mark.parametrize("js", [False, True])
def test_eof_with_short_body(js):
    obs, _ = observe("short", TimeoutError, js)
    assert obs == (200, True, False, "incomplete_read")


@pytest.mark.parametrize("js", [False, True])
def test_whole_response(js):
    (status, reached, healthy, _), out = observe("whole", TimeoutError, js)
    assert status == 200 and reached
    assert healthy and "router_liveness" in out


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


def test_transport_summary_rejects_arbitrary_fields():
    summary = c._router_summary(
        {"base_url": c.DEFAULT_OMNIROUTE_BASE_URL, "error": MARK, "http_status": MARK},
        offline=False,
    )
    assert summary["omniroute_http_status"] is None
    assert summary["omniroute_transport_error"] is None
