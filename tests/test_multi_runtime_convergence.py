"""Unit tests for tracked multi-runtime convergence runner (R5) & OmniRoute/AGY failover (R8)."""

from __future__ import annotations

import io
import json
import pathlib
import shutil
import subprocess
import sys
import urllib.error
from typing import Any

import pytest
from scripts import orca_account_failover as failover_mod
from scripts import run_multi_runtime_convergence as conv_mod

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _FakeHttpResponse:
    """Minimal context-manager HTTP response stub for urllib.request.urlopen mocking."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._buf.close()


def test_convergence_runner_offline_repo_audit_passes(tmp_path: pathlib.Path) -> None:
    """Offline convergence audit succeeds on the clean repository and writes valid JSON."""
    out_file = tmp_path / "convergence_status.json"
    report = conv_mod.run_convergence_audit(
        repo_root=REPO_ROOT,
        offline=True,
        output_path=out_file,
    )
    assert report["schema_version"] == conv_mod.SCHEMA_VERSION
    assert report["ok"] is True, f"Unexpected convergence errors: {report['errors']}"
    assert report["open_gaps_count"] == 0
    assert report["checks"]["live_ports_zero"]["ok"] is True
    assert report["checks"]["risk_kernel_sha256"]["ok"] is True
    assert report["checks"]["ssot_and_byte_budget"]["ok"] is True
    assert report["checks"]["ssot_and_byte_budget"]["agents_md_bytes"] <= 20_000
    assert report["checks"]["mcp_parity_6x6"]["parity_count"] == "6/6"
    assert report["checks"]["worker_and_egress_parity"]["ok"] is True
    assert report["checks"]["generated_runtime_copies"]["ok"] is True
    assert report["checks"]["generated_runtime_copies"]["checked_files"] == 19
    assert report["checks"]["cross_runtime_surfaces"]["ok"] is True
    assert out_file.is_file()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["ok"] is True


def test_convergence_runner_detects_live_port_and_agent_drift(tmp_path: pathlib.Path) -> None:
    """Passive /proc/net/tcp live-port guard and generated-agent drift both fail closed."""
    fake_tcp = tmp_path / "proc_net_tcp"
    # 0FA1 hex == 4001 (forbidden IBKR live port)
    fake_tcp.write_text(
        "  sl  local_address rem_address   st\n   0: 0100007F:0FA1 00000000:0000 0A\n",
        encoding="utf-8",
    )
    assert conv_mod.inspect_passive_live_ports((fake_tcp,)) == [4001]

    # Copy minimal repo subset into tmp_path and inject drift into a generated Codex agent.
    for rel_file in (
        "AGENTS.md",
        "CLAUDE.md",
        ".mcp.json",
        "opencode.json",
        "upstream-map.toml",
        "justfile",
        "src/tier0_sota/risk.py",
        ".claude/settings.json",
        ".claude/mcp-lanes/research-plugins.mcp.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".pi/mcp.json",
    ):
        dst = tmp_path / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel_file, dst)
    for rel_dir in (".claude/agents", ".codex/agents", ".omp/agents"):
        shutil.copytree(REPO_ROOT / rel_dir, tmp_path / rel_dir)

    drifted_codex = tmp_path / ".codex" / "agents" / "paper-gatekeeper.toml"
    drifted_codex.write_text(
        drifted_codex.read_text(encoding="utf-8") + "# manual drift\n",
        encoding="utf-8",
    )
    audit = conv_mod.run_repo_parity_audit(tmp_path, proc_net_paths=(fake_tcp,))
    assert audit["ok"] is False
    assert audit["checks"]["live_ports_zero"]["ok"] is False
    assert audit["checks"]["generated_runtime_copies"]["ok"] is False
    assert (
        ".codex/agents/paper-gatekeeper.toml"
        in (audit["checks"]["generated_runtime_copies"]["drifted_files"])
    )


def test_convergence_runner_cli_offline_json(tmp_path: pathlib.Path) -> None:
    """CLI executes cleanly in --offline --json mode and exits 0."""
    out_file = tmp_path / "cli_convergence.json"
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_multi_runtime_convergence.py"),
            "--offline",
            "--json",
            "--output",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["open_gaps_count"] == 0
    assert out_file.is_file()


def test_convergence_systemd_units_enforce_bounds_and_safety() -> None:
    """Tracked systemd service and timer enforce cgroups, live-port guard, and risk SHA-256."""
    svc_path = REPO_ROOT / "docker" / "systemd" / "tier0-multi-runtime-convergence.service"
    tmr_path = REPO_ROOT / "docker" / "systemd" / "tier0-multi-runtime-convergence.timer"
    assert svc_path.is_file() and tmr_path.is_file()

    svc_txt = svc_path.read_text(encoding="utf-8")
    assert "Type=oneshot" in svc_txt
    assert "CPUQuota=" in svc_txt
    assert "MemoryMax=" in svc_txt
    assert "scripts/run_multi_runtime_convergence.py" in svc_txt
    assert conv_mod.EXPECTED_RISK_SHA256 in svc_txt
    for port in ("4001", "7496", "8798", "8796"):
        assert port in svc_txt

    tmr_txt = tmr_path.read_text(encoding="utf-8")
    assert "OnUnitActiveSec=2h" in tmr_txt
    assert "WantedBy=timers.target" in tmr_txt


def test_omniroute_health_probe_mocked_http_and_loopback_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """probe_omniroute_health parses combos, handles outages, and refuses non-loopback."""

    # 1. Non-loopback host is refused before any network call.
    def _forbid_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("urlopen must never be called for non-loopback OmniRoute URL")

    monkeypatch.setattr(failover_mod.urllib.request, "urlopen", _forbid_urlopen)
    refused = failover_mod.probe_omniroute_health("https://evil.example:20128")
    assert refused["reachable"] is False
    assert refused["healthy"] is False
    assert refused["error"] == "non_loopback_base_url_refused"

    # 2. Healthy mocked loopback /v1/models payload with combos.
    models_payload = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": "auto/best-reasoning", "owned_by": "combo"},
                {"id": "anthropic/claude-opus", "owned_by": "anthropic"},
            ],
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        failover_mod.urllib.request,
        "urlopen",
        lambda _req, timeout=3.0: _FakeHttpResponse(models_payload, status=200),
    )
    ok_res = failover_mod.probe_omniroute_health("http://127.0.0.1:20128")
    assert ok_res["reachable"] is True
    assert ok_res["healthy"] is True
    assert ok_res["total_models"] == 3
    assert ok_res["combo_count"] == 2
    assert ok_res["combos"] == ["auto/best-coding", "auto/best-reasoning"]
    assert ok_res["default_coding_combo_available"] is True
    assert ok_res["error"] is None

    # 3. Connection error degrades fail-soft without raising.
    def _fail_urlopen(_req: Any, timeout: float = 3.0) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(failover_mod.urllib.request, "urlopen", _fail_urlopen)
    down_res = failover_mod.probe_omniroute_health("http://127.0.0.1:20128")
    assert down_res["reachable"] is False
    assert down_res["healthy"] is False
    assert down_res["combo_count"] == 0
    assert down_res["error"] is not None


def test_antigravity_health_and_run_failover_check_with_omniroute(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """orca_account_failover evaluates antigravity alongside claude/codex and probes OmniRoute."""
    fake_orca = {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": "c1",
                "accounts": [{"id": "c1", "email": "cl@example.com"}],
            },
            "codex": {
                "activeAccountId": "x1",
                "accounts": [{"id": "x1", "email": "cx@example.com"}],
            },
            "antigravity": {
                "activeAccountId": "agy-1",
                "accounts": [
                    {"id": "agy-1", "email": "owner.agy@example.com", "planType": "ultra"},
                    {"id": "agy-2", "email": "backup.agy@example.com", "planType": "pro"},
                ],
                "chatUsesAgy": True,
                "chatAgySignedOut": False,
            },
            "rateLimits": {
                "claude": {"status": "ok", "weekly": {"usedPercent": 20}},
                "codex": {"status": "ok", "weekly": {"usedPercent": 15}},
                "antigravityAccounts": [
                    {
                        "accountId": "agy-1",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 35}},
                    },
                    {
                        "accountId": "agy-2",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 10}},
                    },
                ],
            },
        },
    }
    monkeypatch.setattr(failover_mod, "_run_orca_json", lambda _args: fake_orca)
    monkeypatch.setattr(
        failover_mod,
        "probe_omniroute_health",
        lambda _url: {
            "base_url": "http://127.0.0.1:20128",
            "reachable": True,
            "healthy": True,
            "total_models": 592,
            "combo_count": 42,
            "combos": ["auto/best-coding"],
            "default_coding_combo_available": True,
            "latency_ms": 4.2,
            "error": None,
        },
    )

    manifest_out = tmp_path / "failover_status.json"
    report = failover_mod.run_failover_check(
        agents=["claude", "codex", "antigravity"],
        threshold_pct=95.0,
        include_fable=False,
        apply=False,
        manifest_path=manifest_out,
    )
    assert set(report["agents"].keys()) == {"claude", "codex", "antigravity"}
    agy = report["agents"]["antigravity"]
    assert agy["active_account_id"] == "agy-1"
    assert agy["active_label"] == "ow***@example.com"
    assert "owner.agy@example.com" not in json.dumps(report)
    assert agy["active_status"] == "ok"
    assert agy["healthy_alternates_count"] == 1
    assert report["omniroute"]["healthy"] is True
    assert report["omniroute"]["combo_count"] == 42
    assert manifest_out.is_file()


def test_multi_model_ci_workflow_defaults_away_from_loopback_omniroute() -> None:
    """R8: multi-model-sota.yml defaults to all-available and falls back from loopback URLs."""
    wf_text = (REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml").read_text(
        encoding="utf-8"
    )
    assert "default: all-available" in wf_text
    assert "http://127.0.0.1*" in wf_text
    assert "http://localhost*" in wf_text
    assert "ANTHROPIC_API_KEY" in wf_text
    assert "OPENAI_API_KEY" in wf_text
    assert "GEMINI_API_KEY" not in wf_text
