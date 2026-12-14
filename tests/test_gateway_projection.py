"""Item 899, adapted from the gateway projection challenges. All transport is mocked."""

import io
import json
from contextlib import redirect_stdout
from datetime import datetime, timedelta

import pytest
from scripts import orca_account_failover as f
from scripts import run_multi_runtime_convergence as c

from test_multi_runtime_convergence import _FakeHttpResponse

ADDR = "http://127.0.0.1:"
ROUTER = ADDR + "20128"
DEFERRED = ADDR + "20129"
MARK = "source-sentinel-441"
ID = "1" * 32


@pytest.fixture
def emitted(monkeypatch):
    # No child, socket, output file, repository scan or host probe in these fixtures.
    monkeypatch.setattr(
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
        monkeypatch.setattr(c, name, lambda *a, **kw: {"parity_ok": True})

    def deny_write(*a, **kw):
        pytest.fail("unexpected file output")

    monkeypatch.setattr(c, "_atomic_write_json", deny_write)
    monkeypatch.setenv("INVOCATION_ID", ID)
    source = c.run_convergence_audit

    monkeypatch.delenv("OMNIROUTE_BASE_URL", raising=False)
    for key in ("BIFROST_BASE_URL", "NOESIS_GATEWAY_BASE_URL", "GATEWAY_BASE_URL"):
        monkeypatch.setenv(key, DEFERRED)

    def run(origin=None, *, js=True, offline=False, body=None, status=200, legacy=None):
        calls = []
        reports = []

        class FixtureTime(datetime):
            clock = datetime.fromisoformat("2024-02-08T12:00:00+00:00")

            @classmethod
            def now(cls, tz=None):
                cls.clock += timedelta(seconds=1)
                return cls.clock.astimezone(tz)

        monkeypatch.setattr(c, "datetime", FixtureTime)

        def respond(request, *, timeout):
            calls.append((request.get_method(), request.full_url, timeout))
            assert request.header_items() == [("Accept", "application/json")]
            if status is None:
                raise TimeoutError(MARK)
            return _FakeHttpResponse(
                json.dumps({"status": "ok", "private": MARK}).encode() if body is None else body,
                status,
            )

        monkeypatch.setattr(f, "_gateway_open", respond)

        def observe(**kw):
            result = source(**kw)
            if legacy is not None:
                result["host_probes"]["omniroute"] = legacy
            reports.append(result)
            return result

        monkeypatch.setattr(c, "run_convergence_audit", observe)
        opts = ["--output", ""]
        if origin is not None:
            opts.extend(["--omniroute-url", origin])
        if js:
            opts.append("--json")
        if offline:
            opts.append("--offline")
        out = io.StringIO()
        with redirect_stdout(out):
            rc = c.main(opts)
        assert rc == 0 and len(reports) == 1
        report = reports[0]
        assert report["invocation_id"] == ID and report["verdict"] == "PASS"
        assert report["open_gaps_count"] == 0
        value = out.getvalue()
        for forbidden in (MARK, "127.0.0.1", "://", "/api/health", "combos="):
            assert forbidden not in value
        if offline:
            assert calls == [] and report["host_ok"] is None
        if js:
            brief = json.loads(value)
            assert brief["generated_at_utc"] == report["generated_at_utc"]
            assert brief["invocation_id"] == ID
            hosts = brief["host_probes"]
            assert "omniroute_combo_count" not in hosts
        else:
            assert f"generated_at_utc={report['generated_at_utc']}" in value
            assert f"invocation_id={ID}" in value
        return report["host_probes"]["omniroute"], calls, value

    return run


def check_summary(value, js, target, scope, result):
    if js:
        hosts = json.loads(value)["host_probes"]
        assert hosts["omniroute_target"] == target
        assert hosts["omniroute_scope"] == scope
        assert hosts["omniroute_result"] == result
    else:
        assert f"omniroute=(target={target} scope={scope} result={result})" in value


@pytest.mark.parametrize("js", [False, True])
def test_target_and_repeat(emitted, js, monkeypatch):
    raw, calls, first = emitted(js=js)
    assert calls == [("GET", ROUTER + "/api/health", 3.0)]
    assert raw["healthy"] and raw["reachable"]
    assert raw["availability_scope"] == "router_liveness"
    assert MARK not in json.dumps(raw) and "bifrost" not in json.dumps(raw)
    check_summary(first, js, "http_ipv4_loopback:20128", "router_liveness", "ok")
    assert emitted(js=js)[2] == first

    monkeypatch.setenv("OMNIROUTE_BASE_URL", "https://[::1]:21111/")
    _, calls, other = emitted(js=js)
    assert calls == [("GET", "https://[::1]:21111/api/health", 3.0)]
    check_summary(other, js, "https_ipv6_loopback:21111", "router_liveness", "ok")
    _, calls, explicit = emitted(DEFERRED, js=js)
    assert calls == [("GET", DEFERRED + "/api/health", 3.0)]
    check_summary(explicit, js, "http_ipv4_loopback:20129", "router_liveness", "ok")
    assert first != explicit


@pytest.mark.parametrize("js", [False, True])
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, b'{"status":"healthy"}'),
        (200, b'{"status":"OK"}'),
        (200, b'{"status":"ok"}{}'),
        (200, b'{"status":"ok","extra":NaN}'),
        (200, b'{"status":"ok","extra":"\\xff"}'),
        (200, b'{"object":"list","data":[]}'),
        (200, b"[]"),
        (201, b'{"status":"ok"}'),
        (302, b'{"status":"ok"}'),
        (503, b'{"status":"ok"}'),
        (None, b""),
    ],
)
def test_liveness_failures_are_observations(emitted, js, status, body):
    probe, calls, value = emitted(js=js, status=status, body=body)
    assert calls == [("GET", ROUTER + "/api/health", 3.0)]
    assert probe["reachable"] is (status is not None)
    assert probe["healthy"] is False
    assert MARK not in json.dumps(probe)
    result = "unreachable" if status is None else "unhealthy"
    check_summary(value, js, "http_ipv4_loopback:20128", "router_liveness", result)


@pytest.mark.parametrize("js", [False, True])
def test_skipped_and_refused(emitted, js):
    _, _, value = emitted(offline=True, js=js)
    check_summary(value, js, "none", "none", "skipped")
    if js:
        assert json.loads(value)["host_probes"]["omniroute_reachable"] is None
    for url in ("https://example.invalid", ROUTER + "/" + MARK, "http://" + MARK + "@localhost"):
        probe, calls, value = emitted(url, js=js)
        assert not calls and MARK not in json.dumps(probe)
        check_summary(value, js, "refused", "none", "refused")


@pytest.mark.parametrize("js", [False, True])
@pytest.mark.parametrize("eligible", [False, True])
def test_legacy_catalog_never_reports_liveness(emitted, js, eligible):
    legacy = {
        "base_url": DEFERRED,
        "availability_scope": "catalog_only",
        "reachable": True,
        "healthy": eligible,
        "combo_count": 1,
        "combos": [MARK],
    }
    _, _, value = emitted(js=js, legacy=legacy)
    check_summary(
        value,
        js,
        "http_ipv4_loopback:20129",
        "catalog_only",
        "eligible" if eligible else "ineligible",
    )


def test_help_matches_default_and_redaction(monkeypatch, capsys):
    monkeypatch.setenv("OMNIROUTE_BASE_URL", ROUTER + "/" + MARK)
    with pytest.raises(SystemExit) as result:
        c.main(["--help"])
    assert result.value.code == 0
    value = " ".join(capsys.readouterr().out.split())
    assert MARK not in value and "full JSON" not in value
    assert ROUTER in value and "OMNIROUTE_BASE_URL" in value
    assert "liveness" in value and "redacted JSON summary" in value


@pytest.mark.parametrize("bad", [MARK, "0" * 32, None])
def test_unadmitted_source_is_unbound(bad):
    for field in ("generated_at_utc", "invocation_id"):
        report = {"generated_at_utc": "2024-02-08T12:00:00+00:00", "invocation_id": ID}
        report[field] = bad
        brief = c._build_cli_json_summary(report, offline=True)
        assert brief["invocation_id"] == "unbound"
        assert brief["generated_at_utc"] is None
        assert MARK not in json.dumps(brief)
