"""Unit tests for tracked multi-runtime convergence runner (R5) & OmniRoute/AGY failover (R8)."""

from __future__ import annotations

import io
import json
import os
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
    """Minimal context-manager HTTP response stub for private gateway transport mocking."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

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
    assert report["checks"]["worker_and_egress_parity"]["claude_fnox_tier0_denies_ok"] is True
    assert report["checks"]["generated_runtime_copies"]["ok"] is True
    assert report["checks"]["generated_runtime_copies"]["checked_files"] == 19
    assert report["checks"]["cross_runtime_surfaces"]["ok"] is True
    assert report["checks"]["cross_runtime_surfaces"]["codex_review_surface_ok"] is True
    assert report["checks"]["cross_runtime_surfaces"]["pi_review_surface_ok"] is True
    assert report["checks"]["cross_runtime_surfaces"]["gemini_review_surface_ok"] is True
    assert report["checks"]["cross_runtime_surfaces"]["agy_review_surface_ok"] is True
    assert report["checks"]["cross_runtime_surfaces"]["agy_skills_config_ok"] is True
    assert out_file.is_file()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["ok"] is True
    assert written["host_probes"]["omp_mcp_portability"] == {"skipped": True}
    assert written["host_probes"]["agy_cli_parity"] == {"skipped": True}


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
        ".agents/skills.json",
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
    assert "TimeoutStartSec=120" in svc_txt
    assert "scripts/run_multi_runtime_convergence.py" in svc_txt
    assert "scripts/build_sota_tracking_manifest.py --strict" in svc_txt
    assert conv_mod.EXPECTED_RISK_SHA256 in svc_txt
    for port in ("4001", "7496", "8798", "8796"):
        assert port in svc_txt

    tmr_txt = tmr_path.read_text(encoding="utf-8")
    assert "OnUnitActiveSec=2h" in tmr_txt
    assert "WantedBy=timers.target" in tmr_txt

    sa_exe = shutil.which("systemd-analyze")
    if os.name != "nt" and sa_exe is not None:
        sa = subprocess.run(  # noqa: S603
            [sa_exe, "verify", "--man=no", str(svc_path), str(tmr_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sa.returncode == 0, sa.stdout + sa.stderr


def test_omniroute_health_probe_mocked_http_and_loopback_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """probe_omniroute_health parses combos, handles outages, and refuses non-loopback."""

    # 1. Non-loopback host is refused before any network call.
    def _forbid_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("transport must never be called for non-loopback OmniRoute URL")

    monkeypatch.setattr(failover_mod, "_gateway_open", _forbid_open)
    refused = failover_mod.probe_omniroute_health("https://evil.example:20128")
    assert refused["reachable"] is False
    assert refused["healthy"] is False
    assert refused["error"] == "non_loopback_base_url_refused"

    # 2. Healthy mocked loopback /v1/models payload: safe noesis/* combos allowed, auto/* rejected.
    models_payload = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "noesis/coding-sota", "owned_by": "combo"},
                {"id": "noesis/cross-family-eval", "owned_by": "combo"},
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": "auto/best-reasoning", "owned_by": "combo"},
                {"id": "anthropic/claude-opus", "owned_by": "anthropic"},
            ],
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        failover_mod,
        "_gateway_open",
        lambda _req, *, timeout=3.0: _FakeHttpResponse(models_payload, status=200),
    )
    ok_res = failover_mod.probe_omniroute_health("http://127.0.0.1:20128")
    assert ok_res["reachable"] is True
    assert ok_res["healthy"] is True
    assert ok_res["total_models"] == 5
    assert ok_res["combo_count"] == 2
    assert ok_res["rejected_combo_ids_count"] == 2
    assert ok_res["combos"] == ["noesis/coding-sota", "noesis/cross-family-eval"]
    assert ok_res["default_coding_combo_available"] is True
    assert ok_res["error"] is None

    # 3. Connection error degrades fail-soft without raising.
    def _fail_open(_req: Any, *, timeout: float = 3.0) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(failover_mod, "_gateway_open", _fail_open)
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
            "combos": ["noesis/coding-sota"],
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
    """R8: multi-model-sota.yml defaults to all-available and rejects loopback/plaintext URLs."""
    import os
    import shutil
    import subprocess
    import sys

    import yaml

    wf_text = (REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml").read_text(
        encoding="utf-8"
    )
    assert "default: all-available" in wf_text
    assert "ANTHROPIC_API_KEY" in wf_text
    assert "OPENAI_API_KEY" in wf_text
    assert "GEMINI_API_KEY" in wf_text
    assert "GOOGLE_API_KEY" not in wf_text
    assert (
        "google-github-actions/run-gemini-cli@f77273f4c914e4bf38440cf36a0369cb64a37489" in wf_text
    )
    doc = yaml.safe_load(wf_text)
    bash_bin = shutil.which("bash") or "/bin/bash"
    py_dir = str(pathlib.Path(sys.executable).parent)
    clean_path = os.pathsep.join(
        [
            py_dir,
            *(p for p in os.environ.get("PATH", "").split(os.pathsep) if "mise/shims" not in p),
        ]
    )
    for job_name in (
        "claude-omniroute-or-anthropic-banked",
        "codex-omniroute-or-openai",
        "gemini-omniroute",
    ):
        auth_run = next(
            str(s["run"]) for s in doc["jobs"][job_name]["steps"] if s.get("id") == "auth-check"
        )
        fn_start = auth_run.index("is_remote_https_omniroute()")
        fn_end = auth_run.index("\n}\n", fn_start) + 3
        fn = auth_run[fn_start:fn_end]
        for bad_url in (
            "http://127.0.0.1:20128/v1",
            "http://localhost:20128/v1",
            "http://omniroute.example.com/v1",
            "https://127.0.0.1:20128/v1",
        ):
            r = subprocess.run(
                [bash_bin, "-euo", "pipefail", "-c", f"{fn}\nis_remote_https_omniroute"],
                env={
                    **os.environ,
                    "PATH": clean_path,
                    "OMNIROUTE_API_KEY": "synthetic",
                    "OMNIROUTE_BASE_URL": bad_url,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert r.returncode != 0, f"{job_name} unexpectedly admitted {bad_url}"
        ok = subprocess.run(
            [bash_bin, "-euo", "pipefail", "-c", f"{fn}\nis_remote_https_omniroute"],
            env={
                **os.environ,
                "PATH": clean_path,
                "OMNIROUTE_API_KEY": "synthetic",
                "OMNIROUTE_BASE_URL": "https://omniroute.example.com/v1",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok.returncode == 0, f"{job_name} unexpectedly rejected valid https URL: {ok.stderr}"


def test_probe_xerj_version_parity_and_pi_project_trust(
    tmp_path: pathlib.Path,
) -> None:
    """Verify host xerj binary drift detection and pi project trust / worktree CWD probes."""
    docker_dir = tmp_path / "docker"
    docker_dir.mkdir(parents=True)
    (docker_dir / "Dockerfile.xerj").write_text("ARG XERJ_VERSION=1.0.0-rc.105\n", encoding="utf-8")

    drift_xerj = conv_mod.probe_xerj_version_parity(
        tmp_path,
        xerj_probe={
            "installed": True,
            "path": "/usr/local/bin/xerj",
            "version": "xerj v1.0.0-rc.104",
        },
    )
    assert drift_xerj["parity_ok"] is False
    assert drift_xerj["drift"] == "xerj_host_version_drift:1.0.0-rc.104!=1.0.0-rc.105"

    ok_xerj = conv_mod.probe_xerj_version_parity(
        tmp_path,
        xerj_probe={
            "installed": True,
            "path": "/usr/local/bin/xerj",
            "version": "xerj v1.0.0-rc.105",
        },
    )
    assert ok_xerj["parity_ok"] is True
    assert ok_xerj["drift"] is None

    # Stub pi CLI + global ~/.pi/agent/mcp.json to test untrusted project & hardcoded prod CWD.
    stub_pi_untrusted = tmp_path / "pi_untrusted"
    stub_pi_untrusted.write_text(
        f"#!{sys.executable}\n"
        "print('Project MCP config in .pi/mcp.json is not trusted; skipped.')\n",
        encoding="utf-8",
    )
    stub_pi_untrusted.chmod(0o755)
    bad_global_mcp = tmp_path / "global_mcp_bad.json"
    bad_global_mcp.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "nautilus-engine": {
                        "cwd": "/mnt/z/noesis",
                        "env": {
                            "UV_PROJECT_ENVIRONMENT": (
                                f"{pathlib.Path.home().as_posix()}/noesis/.venv"
                            )
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    bad_pi = conv_mod.probe_pi_project_trust(
        tmp_path, pi_bin=str(stub_pi_untrusted), pi_agent_mcp_path=bad_global_mcp
    )
    assert bad_pi["project_trusted"] is False
    assert bad_pi["global_worktree_safe"] is False
    assert bad_pi["parity_ok"] is False
    assert "pi_project_untrusted" in str(bad_pi["drift"])
    assert "pi_global_mcp_hardcodes_prod" in str(bad_pi["drift"])

    stub_pi_ok = tmp_path / "pi_ok"
    stub_pi_ok.write_text(
        f"#!{sys.executable}\n"
        "print('nautilus-engine (project)\\ncodebase-memory (project)\\nxerj (project)')\n",
        encoding="utf-8",
    )
    stub_pi_ok.chmod(0o755)
    clean_global_mcp = tmp_path / "global_mcp_ok.json"
    clean_global_mcp.write_text(json.dumps({"mcpServers": {}}), encoding="utf-8")
    ok_pi = conv_mod.probe_pi_project_trust(
        tmp_path, pi_bin=str(stub_pi_ok), pi_agent_mcp_path=clean_global_mcp
    )
    assert ok_pi["project_trusted"] is True
    assert ok_pi["global_worktree_safe"] is True
    assert ok_pi["parity_ok"] is True
    assert ok_pi["drift"] is None

    # Stub ~/.omp/agent/mcp.json portability checks (missing, hardcoded prod, portable uv).
    missing_omp = conv_mod.probe_omp_mcp_portability(tmp_path / "missing_omp_mcp.json")
    assert missing_omp["config_present"] is False
    assert missing_omp["parity_ok"] is True
    assert missing_omp["drift"] is None

    bad_omp_mcp = tmp_path / "omp_mcp_bad.json"
    home_posix = pathlib.Path.home().as_posix()
    bad_omp_mcp.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "nautilus-engine": {
                        "command": f"{home_posix}/noesis/.venv/bin/python",
                        "args": ["/mnt/z/noesis/scripts/nautilus_mcp_server.py"],
                        "cwd": "/mnt/z/noesis",
                        "env": {
                            "PYTHONPATH": "/mnt/z/noesis/src:/mnt/z/noesis",
                            "UV_PROJECT_ENVIRONMENT": f"{home_posix}/noesis/.venv",
                            "CUSTOM_ENV_DO_NOT_LEAK": "sentinel-value",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    bad_omp = conv_mod.probe_omp_mcp_portability(bad_omp_mcp)
    assert bad_omp["config_present"] is True
    assert bad_omp["global_worktree_safe"] is False
    assert bad_omp["parity_ok"] is False
    assert bad_omp["drift"] == "omp_global_mcp_hardcodes_prod"
    assert bad_omp["hardcoded_prod_fields"] == [
        "PYTHONPATH",
        "UV_PROJECT_ENVIRONMENT",
        "args",
        "command",
        "cwd",
    ]
    assert "sentinel-value" not in json.dumps(bad_omp)
    assert "CUSTOM_ENV_DO_NOT_LEAK" not in json.dumps(bad_omp)

    clean_omp_mcp = tmp_path / "omp_mcp_ok.json"
    clean_omp_mcp.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "nautilus-engine": {
                        "command": "uv",
                        "args": ["run", "--no-sync", "python", "scripts/nautilus_mcp_server.py"],
                        "env": {},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    ok_omp = conv_mod.probe_omp_mcp_portability(clean_omp_mcp)
    assert ok_omp["config_present"] is True
    assert ok_omp["global_worktree_safe"] is True
    assert ok_omp["hardcoded_prod_fields"] == []
    assert ok_omp["parity_ok"] is True
    assert ok_omp["drift"] is None


def test_convergence_runner_validates_github_governance_and_cli_lifecycle(
    tmp_path: pathlib.Path,
) -> None:
    """Offline check verifies ruleset, lifecycle recipes & orca.yaml and fails closed."""
    report = conv_mod.run_convergence_audit(repo_root=REPO_ROOT, offline=True, output_path=None)
    gov = report["checks"]["github_governance_and_cli_lifecycle"]
    assert gov["ok"] is True
    assert gov["ruleset_ok"] is True
    assert gov["recipes_ok"] is True
    assert gov["missing_recipes"] == []
    assert gov["orca_yaml_ok"] is True
    assert gov["codex_normal_speed_ok"] is True
    assert gov["core_skills_ok"] is True
    assert gov["missing_core_skills"] == []
    assert report["host_probes"]["lifecycle_clis"] == {}
    assert report["host_probes"]["user_scope_harnesses"] == {"skipped": True}

    # Verify fail-closed on drifted ruleset & missing recipe in isolated tmp_path.
    for rel_file in (
        "AGENTS.md",
        "CLAUDE.md",
        ".mcp.json",
        "opencode.json",
        "upstream-map.toml",
        "justfile",
        "orca.yaml",
        ".github/rulesets/protect-main.json",
        "src/tier0_sota/risk.py",
        ".claude/settings.json",
        ".claude/mcp-lanes/research-plugins.mcp.json",
        ".agents/skills.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".pi/mcp.json",
    ):
        dst = tmp_path / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel_file, dst)
    for rel_dir in (".claude/agents", ".claude/skills", ".codex/agents", ".omp/agents"):
        shutil.copytree(REPO_ROOT / rel_dir, tmp_path / rel_dir)

    clean_audit = conv_mod.run_repo_parity_audit(tmp_path)
    assert clean_audit["checks"]["github_governance_and_cli_lifecycle"]["ok"] is True

    # Each failure mode must fail closed independently.
    cdx_path = tmp_path / ".codex" / "config.toml"
    cdx_orig = cdx_path.read_text(encoding="utf-8")
    rs_path = tmp_path / ".github" / "rulesets" / "protect-main.json"
    rs_orig = rs_path.read_text(encoding="utf-8")
    jf_path = tmp_path / "justfile"
    jf_orig = jf_path.read_text(encoding="utf-8")
    orca_path = tmp_path / "orca.yaml"
    orca_orig = orca_path.read_text(encoding="utf-8")

    for normal, accelerated in (
        ('service_tier = "default"', 'service_tier = "priority"'),
        ("\nfast_mode = false", "\nfast_mode = true"),
        ("ultrafast_mode = false", "ultrafast_mode = true"),
    ):
        cdx_path.write_text(cdx_orig.replace(normal, accelerated), encoding="utf-8")
        drifted = conv_mod.run_repo_parity_audit(tmp_path)
        assert drifted["ok"] is False
        assert (
            drifted["checks"]["github_governance_and_cli_lifecycle"]["codex_normal_speed_ok"]
            is False
        )
    cdx_path.write_text(cdx_orig, encoding="utf-8")

    # 2. Malformed rules array fails cleanly (no AttributeError) + target/pr checks.
    bad_rules_doc = json.loads(rs_orig)
    bad_rules_doc["rules"] = [[]]
    rs_path.write_text(json.dumps(bad_rules_doc), encoding="utf-8")
    a3 = conv_mod.run_repo_parity_audit(tmp_path)
    assert a3["ok"] is False
    assert (
        "ruleset_invalid_rules_array"
        in (a3["checks"]["github_governance_and_cli_lifecycle"]["ruleset_errors"])
    )
    bad_target_doc = json.loads(rs_orig)
    bad_target_doc["target"] = "tag"
    bad_target_doc["rules"] = [
        r for r in bad_target_doc["rules"] if r.get("type") != "pull_request"
    ]
    rs_path.write_text(json.dumps(bad_target_doc), encoding="utf-8")
    a4 = conv_mod.run_repo_parity_audit(tmp_path)
    errs4 = a4["checks"]["github_governance_and_cli_lifecycle"]["ruleset_errors"]
    assert "ruleset_target_not_branch" in errs4
    assert "ruleset_missing_pull_request_rule" in errs4
    rs_path.write_text(rs_orig, encoding="utf-8")

    # 3. Replacing recipe with variable assignment `stack-sync := "disabled"` must be caught.
    jf_path.write_text(
        jf_orig.replace("stack-sync:", 'stack-sync := "disabled"\nremoved-stack-sync:'),
        encoding="utf-8",
    )
    a5 = conv_mod.run_repo_parity_audit(tmp_path)
    assert a5["ok"] is False
    assert "stack-sync" in a5["checks"]["github_governance_and_cli_lifecycle"]["missing_recipes"]
    jf_path.write_text(jf_orig, encoding="utf-8")

    # 4. Missing core skill and drifted orca.yaml fail closed independently.
    skill_md = tmp_path / ".claude" / "skills" / "orca-cli" / "SKILL.md"
    skill_orig = skill_md.read_text(encoding="utf-8")
    skill_md.unlink()
    a6 = conv_mod.run_repo_parity_audit(tmp_path)
    assert a6["ok"] is False
    assert a6["checks"]["github_governance_and_cli_lifecycle"]["core_skills_ok"] is False
    assert "orca-cli" in a6["checks"]["github_governance_and_cli_lifecycle"]["missing_core_skills"]
    skill_md.write_text(skill_orig, encoding="utf-8")

    orca_path.write_text(
        orca_orig.replace("wait-for-setup", "start-immediately")
        + "\n# setupAgentStartupPolicy: wait-for-setup\n",
        encoding="utf-8",
    )
    a7 = conv_mod.run_repo_parity_audit(tmp_path)
    assert a7["ok"] is False
    assert a7["checks"]["github_governance_and_cli_lifecycle"]["orca_yaml_ok"] is False
    orca_path.write_text(orca_orig, encoding="utf-8")

    # 5. Missing review-agy surface fails closed.
    jf_path.write_text(jf_orig.replace("review-agy", "review-removed"), encoding="utf-8")
    a8 = conv_mod.run_repo_parity_audit(tmp_path)
    assert a8["ok"] is False
    assert a8["checks"]["cross_runtime_surfaces"]["agy_review_surface_ok"] is False
    assert "review-agy" in a8["checks"]["github_governance_and_cli_lifecycle"]["missing_recipes"]


def test_probe_agy_cli_parity(tmp_path: pathlib.Path) -> None:
    """Verify non-secret AGY CLI parity probe across missing/drifted/collapsed/Neon states."""
    repo_dir = tmp_path / "repo"
    (repo_dir / ".agents").mkdir(parents=True)
    (repo_dir / ".agents" / "skills.json").write_text(
        json.dumps({"entries": [{"path": ".claude/skills"}]}),
        encoding="utf-8",
    )
    fake_agy = {"installed": True, "path": "/usr/local/bin/agy", "version": "1.5.20"}

    # 1. Missing settings.json
    home_missing = tmp_path / "home_missing"
    home_missing.mkdir()
    missing_res = conv_mod.probe_agy_cli_parity(
        home_dir=home_missing, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert missing_res["settings_present"] is False
    assert missing_res["parity_ok"] is False
    assert missing_res["drift"] == "agy_cli_settings_missing"

    # 2. Wrong model
    home_wrong = tmp_path / "home_wrong"
    (home_wrong / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_wrong / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "gemini-4-carbon-high",
                "agentMode": "auto",
                "enableTerminalSandbox": True,
                "orchestrator": {
                    "planner": "gemini-4-neon-xhigh",
                    "executor": "gemini-4-hydrogen-high",
                },
            }
        ),
        encoding="utf-8",
    )
    wrong_res = conv_mod.probe_agy_cli_parity(
        home_dir=home_wrong, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert wrong_res["parity_ok"] is False
    assert wrong_res["neon_model_ok"] is False
    assert "agy_cli_model_drift:gemini-4-carbon-high" in str(wrong_res["drift"])

    # 3. Collapsed planner == executor
    home_collapsed = tmp_path / "home_collapsed"
    (home_collapsed / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_collapsed / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "gemini-pro-orchestrator-neon",
                "agentMode": "auto",
                "enableTerminalSandbox": True,
                "orchestrator": {
                    "planner": "gemini-4-neon-xhigh",
                    "executor": "gemini-4-neon-xhigh",
                },
            }
        ),
        encoding="utf-8",
    )
    collapsed_res = conv_mod.probe_agy_cli_parity(
        home_dir=home_collapsed, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert collapsed_res["parity_ok"] is False
    assert collapsed_res["dual_model_distinct"] is False
    assert "agy_orchestrator_planner_executor_not_distinct" in str(collapsed_res["drift"])

    # 4. Absent CLI (installed=False) and non-zero probe exit MUST fail closed.
    home_ok = tmp_path / "home_ok"
    (home_ok / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_ok / ".gemini" / "config").mkdir(parents=True)
    (home_ok / ".gemini" / "config" / "skills.json").write_text(
        json.dumps({"entries": [{"path": "/mnt/z/noesis/.claude/skills"}]}),
        encoding="utf-8",
    )
    (home_ok / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "gemini-pro-orchestrator-neon",
                "agentMode": "auto",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": False,
                "orchestrator": {
                    "planner": "gemini-4-neon-xhigh",
                    "executor": "gemini-4-hydrogen-high",
                },
            }
        ),
        encoding="utf-8",
    )
    not_installed = conv_mod.probe_agy_cli_parity(
        home_dir=home_ok,
        repo_root=repo_dir,
        agy_probe={"installed": False, "path": None, "version": None},
    )
    assert not_installed["installed"] is False
    assert not_installed["parity_ok"] is False
    assert "agy_cli_not_installed" in str(not_installed["drift"])

    broken_cli = conv_mod.probe_agy_cli_parity(
        home_dir=home_ok,
        repo_root=repo_dir,
        agy_probe={
            "installed": True,
            "path": "/usr/local/bin/agy",
            "version": None,
            "returncode": 1,
        },
    )
    assert broken_cli["cli_healthy"] is False
    assert broken_cli["parity_ok"] is False
    assert "agy_cli_probe_failed" in str(broken_cli["drift"])

    # 5. Non-Neon planner/executor models (even when distinct) MUST fail closed.
    home_non_neon_roles = tmp_path / "home_non_neon_roles"
    (home_non_neon_roles / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_non_neon_roles / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "gemini-pro-orchestrator-neon",
                "agentMode": "auto",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": False,
                "orchestrator": {
                    "planner": "gemini-4-carbon-high",
                    "executor": "some-other-model",
                },
            }
        ),
        encoding="utf-8",
    )
    non_neon_roles = conv_mod.probe_agy_cli_parity(
        home_dir=home_non_neon_roles, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert non_neon_roles["parity_ok"] is False
    assert non_neon_roles["planner_model_ok"] is False
    assert non_neon_roles["executor_model_ok"] is False
    assert "agy_orchestrator_planner_drift:gemini-4-carbon-high" in str(non_neon_roles["drift"])
    assert "agy_orchestrator_executor_drift:some-other-model" in str(non_neon_roles["drift"])

    # 6. allowNonWorkspaceAccess=True MUST fail closed.
    home_open_ws = tmp_path / "home_open_ws"
    (home_open_ws / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_open_ws / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "gemini-pro-orchestrator-neon",
                "agentMode": "auto",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": True,
                "orchestrator": {
                    "planner": "gemini-4-neon-xhigh",
                    "executor": "gemini-4-hydrogen-high",
                },
            }
        ),
        encoding="utf-8",
    )
    open_ws = conv_mod.probe_agy_cli_parity(
        home_dir=home_open_ws, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert open_ws["parity_ok"] is False
    assert open_ws["allow_non_workspace_ok"] is False
    assert "agy_cli_allow_non_workspace_access_enabled" in str(open_ws["drift"])

    # 7. Missing .agents/skills.json mapping MUST fail closed.
    repo_no_skills = tmp_path / "repo_no_skills"
    repo_no_skills.mkdir()
    missing_skills = conv_mod.probe_agy_cli_parity(
        home_dir=home_ok, repo_root=repo_no_skills, agy_probe=fake_agy
    )
    assert missing_skills["repo_agents_skills_ok"] is False
    assert missing_skills["parity_ok"] is False
    assert "agy_repo_skills_json_missing_or_invalid" in str(missing_skills["drift"])

    # 8. Combined fixture with all 4 defects simultaneously MUST fail closed on all 4.
    home_all_bad = tmp_path / "home_all_bad"
    (home_all_bad / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_all_bad / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "gemini-pro-orchestrator-neon",
                "agentMode": "auto",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": True,
                "orchestrator": {
                    "planner": "rogue-planner",
                    "executor": "rogue-executor",
                },
            }
        ),
        encoding="utf-8",
    )
    all_bad = conv_mod.probe_agy_cli_parity(
        home_dir=home_all_bad,
        repo_root=repo_no_skills,
        agy_probe={"installed": False, "path": None, "version": None},
    )
    assert all_bad["parity_ok"] is False
    for expected_reason in (
        "agy_cli_not_installed",
        "agy_orchestrator_planner_drift:rogue-planner",
        "agy_orchestrator_executor_drift:rogue-executor",
        "agy_cli_allow_non_workspace_access_enabled",
        "agy_repo_skills_json_missing_or_invalid",
    ):
        assert expected_reason in str(all_bad["drift"])

    # 9. Valid Neon Orchestrator default passes cleanly.
    ok_res = conv_mod.probe_agy_cli_parity(home_dir=home_ok, repo_root=repo_dir, agy_probe=fake_agy)
    assert ok_res["parity_ok"] is True
    assert ok_res["drift"] is None
    assert ok_res["cli_healthy"] is True
    assert ok_res["neon_model_ok"] is True
    assert ok_res["planner_model_ok"] is True
    assert ok_res["executor_model_ok"] is True
    assert ok_res["dual_model_distinct"] is True
    assert ok_res["sandbox_enabled"] is True
    assert ok_res["allow_non_workspace_ok"] is True
    assert ok_res["user_skills_json_present"] is True
    assert ok_res["repo_agents_skills_ok"] is True

    # 10. Canonical Mac direct Neon model ("Gemini 4 Neon (XHigh)", no orchestrator block)
    #     passes cleanly while still enforcing sandbox, non-workspace deny, and valid sub-tiers.
    home_mac_direct = tmp_path / "home_mac_direct"
    (home_mac_direct / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_mac_direct / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "Gemini 4 Neon (XHigh)",
                "enableTerminalSandbox": True,
                "toolPermission": "proceed-in-sandbox",
            }
        ),
        encoding="utf-8",
    )
    mac_direct_res = conv_mod.probe_agy_cli_parity(
        home_dir=home_mac_direct, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert mac_direct_res["parity_ok"] is True
    assert mac_direct_res["drift"] is None
    assert mac_direct_res["direct_neon_mode"] is True
    assert mac_direct_res["dual_model_distinct"] is None
    assert mac_direct_res["neon_model_ok"] is True
    assert mac_direct_res["sandbox_enabled"] is True
    assert mac_direct_res["allow_non_workspace_ok"] is True

    # Direct low-tier Neon ("Gemini 4 Neon (Low)") and direct Neon with rogue orchestrator block
    # or disabled sandbox MUST still fail closed.
    home_mac_low = tmp_path / "home_mac_low"
    (home_mac_low / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_mac_low / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps({"model": "Gemini 4 Neon (Low)", "enableTerminalSandbox": True}),
        encoding="utf-8",
    )
    mac_low_res = conv_mod.probe_agy_cli_parity(
        home_dir=home_mac_low, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert mac_low_res["parity_ok"] is False
    assert "agy_cli_model_drift:Gemini 4 Neon (Low)" in str(mac_low_res["drift"])

    home_mac_rogue_orch = tmp_path / "home_mac_rogue_orch"
    (home_mac_rogue_orch / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_mac_rogue_orch / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "Gemini 4 Neon (XHigh)",
                "enableTerminalSandbox": True,
                "orchestrator": {"planner": "rogue", "executor": "rogue"},
            }
        ),
        encoding="utf-8",
    )
    mac_rogue_res = conv_mod.probe_agy_cli_parity(
        home_dir=home_mac_rogue_orch, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert mac_rogue_res["parity_ok"] is False
    assert mac_rogue_res["direct_neon_mode"] is False
    assert "agy_orchestrator_planner_drift:rogue" in str(mac_rogue_res["drift"])


def test_convergence_runner_distinguishes_offline_and_fails_on_live_host_drift(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline mode skips host probes (host_ok=None); live mode fails exit status on host drift."""
    # Offline mode keeps repo_ok=True, host_ok=None, ok=True.
    offline_rep = conv_mod.run_convergence_audit(repo_root=REPO_ROOT, offline=True)
    assert offline_rep["offline"] is True
    assert offline_rep["repo_ok"] is True
    assert offline_rep["host_ok"] is None
    assert offline_rep["ok"] is True
    offline_summary = conv_mod._build_cli_json_summary(offline_rep, offline=True)
    assert offline_summary["repo_ok"] is True
    assert offline_summary["host_ok"] is None
    assert offline_summary["ok"] is True

    # Live mode with clean host probes passes with exit code 0.
    monkeypatch.setattr(
        conv_mod, "probe_xerj_version_parity", lambda *_a, **_kw: {"parity_ok": True, "drift": None}
    )
    monkeypatch.setattr(
        conv_mod, "probe_pi_project_trust", lambda *_a, **_kw: {"parity_ok": True, "drift": None}
    )
    monkeypatch.setattr(
        conv_mod, "probe_omp_mcp_portability", lambda *_a, **_kw: {"parity_ok": True, "drift": None}
    )
    monkeypatch.setattr(
        conv_mod, "_probe_orca_runtime", lambda: {"installed": True, "healthy": True, "error": None}
    )
    monkeypatch.setattr(
        conv_mod,
        "probe_omniroute_health",
        lambda *_a, **_kw: {"reachable": True, "healthy": True, "combo_count": 10},
    )
    monkeypatch.setattr(
        conv_mod,
        "_probe_cli_version",
        lambda name: {
            "binary": name,
            "installed": True,
            "path": f"/usr/bin/{name}",
            "version": "1.0.0",
            "returncode": 0,
        },
    )
    monkeypatch.setattr(conv_mod, "_probe_user_scope_harnesses", lambda **_kw: {"ok": True})
    monkeypatch.setattr(
        conv_mod,
        "probe_agy_cli_parity",
        lambda *_a, **_kw: {"parity_ok": True, "drift": None},
    )

    clean_out = tmp_path / "live_clean.json"
    clean_rc = conv_mod.main(["--repo-root", str(REPO_ROOT), "--output", str(clean_out), "--json"])
    assert clean_rc == 0
    clean_written = json.loads(clean_out.read_text(encoding="utf-8"))
    assert clean_written["repo_ok"] is True
    assert clean_written["host_ok"] is True
    assert clean_written["ok"] is True
    assert clean_written["host_errors"] == []

    # Live mode with AGY host drift surfaces host_ok=False, ok=False, and exit code 1.
    monkeypatch.setattr(
        conv_mod,
        "probe_agy_cli_parity",
        lambda *_a, **_kw: {
            "parity_ok": False,
            "drift": "agy_cli_not_installed;agy_cli_allow_non_workspace_access_enabled",
        },
    )
    drifted_out = tmp_path / "live_drifted.json"
    drifted_rc = conv_mod.main(
        ["--repo-root", str(REPO_ROOT), "--output", str(drifted_out), "--json"]
    )
    assert drifted_rc == 1
    drifted_written = json.loads(drifted_out.read_text(encoding="utf-8"))
    assert drifted_written["repo_ok"] is True
    assert drifted_written["host_ok"] is False
    assert drifted_written["ok"] is False
    assert drifted_written["open_gaps_count"] >= 1
    assert any("agy_cli_not_installed" in err for err in drifted_written["errors"])
    assert any(
        "agy_cli_allow_non_workspace_access_enabled" in err
        for err in drifted_written["host_errors"]
    )
