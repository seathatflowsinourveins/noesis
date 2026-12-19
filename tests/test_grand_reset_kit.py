"""Verification tests for the Zero-Hook Disk-Z + WSL2 Grand-Reset kit, ADRs & Docker."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import importlib.util
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import threading
import tomllib
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_PORTS = ("4001", "7496", "8798", "8796")
MADR_SECTIONS = (
    "## Context and Problem Statement",
    "## Decision Drivers",
    "## Considered Options",
    "## Decision Outcome",
    "### Confirmation",
    "## Consequences",
    "## Pros and Cons of the Options",
    "## More Information",
)
BANNED_IMPORT_RE = re.compile(
    r"(?m)^\s*(?:import|from)\s+(?:yfinance|backtrader|vectorbt|talib|mlfinlab)\b"
)
LIVE_ENABLE_RE = re.compile(r"live_execution_enabled\s*[:=]\s*(?:true|True|1)\b")
ISOLATED_CLI_SPEC_RE = re.compile(r"--(?:from|with)[ =](\S+)")
EXACT_PYPI_PIN_RE = re.compile(r"[A-Za-z0-9._-]+==\d+(?:\.\d+)+")


def _resolve_pwsh_exe() -> str | None:
    """Return a working pwsh binary, handling unconfigured mise shims without mutating $HOME."""
    candidates: list[str] = []
    which_pwsh = shutil.which("pwsh")
    if which_pwsh is not None:
        candidates.append(which_pwsh)
    mise_install_roots = [
        Path.home() / ".local" / "share" / "mise" / "installs" / "aqua-power-shell-power-shell",
    ]
    if which_pwsh is not None:
        mise_install_roots.append(
            Path(which_pwsh).resolve().parent.parent / "installs" / "aqua-power-shell-power-shell"
        )
    for root in mise_install_roots:
        if root.is_dir():
            for bin_path in sorted(root.glob("*/pwsh"), reverse=True):
                if bin_path.is_file() and os.access(bin_path, os.X_OK):
                    candidates.append(str(bin_path))
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        probe = subprocess.run(  # noqa: S603
            [cand, "-NoProfile", "-Command", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return cand
    return None


def test_zero_self_invented_hooks_and_native_uv_mcps() -> None:
    assert not (REPO_ROOT / ".codex" / "hooks.json").exists()

    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text("utf-8"))
    gemini_cfg = json.loads((REPO_ROOT / ".gemini" / "settings.json").read_text("utf-8"))
    assert "hooks" not in claude_cfg and "hooks" not in gemini_cfg

    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text("utf-8"))
    assert "hooks" not in codex_cfg
    assert "hooks" not in codex_cfg.get("features", {})
    assert codex_cfg.get("sandbox_mode") == "workspace-write"
    for srv in ("nautilus-engine", "edgartools"):
        assert codex_cfg["mcp_servers"][srv]["command"] == "uv"

    mcp_root = json.loads((REPO_ROOT / ".mcp.json").read_text("utf-8"))["mcpServers"]
    pi_mcp = json.loads((REPO_ROOT / ".pi" / "mcp.json").read_text("utf-8"))["mcpServers"]
    opencode_mcp = json.loads((REPO_ROOT / "opencode.json").read_text("utf-8"))["mcp"]["servers"]
    for cfg_map in (mcp_root, claude_cfg["mcpServers"], gemini_cfg["mcpServers"], pi_mcp):
        for srv in ("nautilus-engine", "edgartools"):
            assert cfg_map[srv]["command"] == "uv"
            assert "bash" not in cfg_map[srv]["command"]
    for srv in ("nautilus-engine", "edgartools"):
        assert opencode_mcp[srv]["command"][0] == "uv"

    for p in (
        ".mcp.json",
        ".claude/settings.json",
        ".gemini/settings.json",
        ".codex/config.toml",
        "opencode.json",
        ".pi/mcp.json",
    ):
        assert "bash -c" not in (REPO_ROOT / p).read_text(encoding="utf-8")


def test_few_line_harnesses_mcp_lanes_and_sota_manifest() -> None:
    agent_files = sorted((REPO_ROOT / ".claude" / "agents").glob("*.md"))
    assert {p.name for p in agent_files} >= {
        "tier0-grand-central.md",
        "pit-data-engineer.md",
        "quant-falsifier.md",
        "code-intel-redteam.md",
        "observability-operator.md",
        "paper-farm-operator.md",
        "tv-pine-specialist.md",
        "memory-rag-evolution.md",
        "paper-gatekeeper.md",
    }
    for agent_p in agent_files:
        lines = agent_p.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 20, f"{agent_p.name} exceeds 20 lines ({len(lines)})"

    gk = (REPO_ROOT / ".claude" / "agents" / "paper-gatekeeper.md").read_text(encoding="utf-8")
    assert "permissionMode: plan" in gk

    cmd_files = sorted((REPO_ROOT / ".claude" / "commands").glob("*.md"))
    assert {p.name for p in cmd_files} >= {
        "lane-sim.md",
        "lane-paper.md",
        "lane-tv.md",
        "lane-live.md",
        "grand-reset-verify.md",
    }
    for cmd_p in cmd_files:
        lines = cmd_p.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 12, f"{cmd_p.name} exceeds 12 lines ({len(lines)})"

    lanes_dir = REPO_ROOT / ".claude" / "mcp-lanes"
    for lane in ("sim", "paper", "tv", "gate"):
        lp = lanes_dir / f"{lane}.mcp.json"
        assert lp.is_file(), f"Missing scoped lane config {lp}"
        doc = json.loads(lp.read_text(encoding="utf-8"))
        assert "mcpServers" in doc and len(doc["mcpServers"]) >= 2

    assert (REPO_ROOT / ".opencode" / "commands" / "verify-tier0.md").is_file()

    sota = json.loads((REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text("utf-8"))
    assert sota["schema_version"] == "tier0.sota-starred-beyond-manifest.v1"
    assert sota["zero_self_invented_hooks"] is True
    assert {f"L{i}" for i in range(11)}.issubset(sota["active_winners_by_layer"])

    lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text("utf-8"))
    assert lock["skills_count"] == len(lock["skills"]) == 46
    for entry in lock["skills"]:
        assert len(entry["skill_sha256"]) == 64
        assert (REPO_ROOT / ".claude" / "skills" / entry["skill"] / "SKILL.md").is_file()

    agy_skills_cfg = REPO_ROOT / ".agents" / "skills.json"
    assert agy_skills_cfg.is_file(), "Missing .agents/skills.json"
    agy_skills_doc = json.loads(agy_skills_cfg.read_text("utf-8"))
    assert {"path": ".claude/skills"} in agy_skills_doc.get("entries", [])


def test_zero_legacy_references_and_zero_yfinance_in_uv_lock() -> None:
    uv_lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    assert "yfinance" not in uv_lock.lower(), "uv.lock must contain 0 yfinance entries"

    legacy_rx = re.compile(
        r"tier0-quant(?!-falsification)|sota_compounding_1000rpm_harness|"
        r"CLEAN LIVE|sota-live-tv-harness"
    )
    targets: list[Path] = [REPO_ROOT / "pyproject.toml"]
    targets.extend((REPO_ROOT / "scripts" / "grand_reset").rglob("*"))
    targets.extend((REPO_ROOT / "docs").rglob("*"))
    targets.extend((REPO_ROOT / "src").rglob("*.py"))

    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        hit = legacy_rx.search(text)
        assert hit is None, f"Stale legacy token {hit.group(0)!r} found in {path}"


def test_madr_adrs_catalog_and_zensical_toml() -> None:
    z_cfg = tomllib.loads((REPO_ROOT / "zensical.toml").read_text(encoding="utf-8"))
    assert z_cfg["project"]["docs_dir"] == "docs"
    assert (REPO_ROOT / "docs" / "index.md").is_file()
    catalog = (REPO_ROOT / "docs" / "adr" / "CATALOG.md").read_text(encoding="utf-8")
    assert "sole source of truth" in catalog.lower()
    assert "superseded by adr-" in catalog.lower()

    adr_paths = sorted((REPO_ROOT / "docs" / "adr").glob("ADR-*.md"))
    assert len(adr_paths) >= 25
    assert (REPO_ROOT / "docs" / "adr" / "ADR-0022.md").is_file()
    assert (REPO_ROOT / "docs" / "adr" / "ADR-0023.md").is_file()
    assert (REPO_ROOT / "docs" / "adr" / "ADR-0024.md").is_file()
    assert (REPO_ROOT / "docs" / "adr" / "ADR-0025.md").is_file()
    nav_targets = [next(iter(item.values())) for item in z_cfg["project"]["nav"]]
    for adr_path in adr_paths:
        assert f"adr/{adr_path.name}" in nav_targets, f"{adr_path.name} missing from zensical.toml"
        assert adr_path.name in catalog, f"{adr_path.name} missing from CATALOG.md"
        body = adr_path.read_text(encoding="utf-8")
        for sec in MADR_SECTIONS:
            assert sec in body, f"{adr_path.name} missing MADR section {sec}"
        assert not BANNED_IMPORT_RE.search(body), f"{adr_path.name} endorses banned import"
        assert not LIVE_ENABLE_RE.search(body), f"{adr_path.name} enables live execution"


def test_docker_compose_sota_yaml_mounts_and_no_live_ports() -> None:
    compose_path = REPO_ROOT / "docker" / "compose.sota.yml"
    doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict) and "services" in doc
    assert doc.get("name") == "docker"
    assert doc["networks"]["default"]["ipam"]["config"] == [
        {"subnet": "172.18.0.0/16", "gateway": "172.18.0.1"}
    ]
    assert "alertmanager_data" in doc.get("volumes", {})
    services = doc["services"]
    assert len(services) >= 10

    for ro_svc in (
        "mlflow",
        "optuna-dashboard",
        "dagster-code-server",
        "dagster-webserver",
        "dagster-daemon",
        "inspect-view",
    ):
        assert "${TIER0_REPO_ROOT:-..}:/workspace:ro" in services[ro_svc].get("volumes", []), ro_svc
    assert services["dagster-code-server"]["mem_limit"] == "4g"
    assert (
        "${TIER0_DATA_ROOT:-${HOME}/sota-data}/nautilus-catalog:/sota-data/nautilus-catalog"
        in services["dagster-code-server"]["volumes"]
    )
    for hardened_name, hardened_svc in services.items():
        assert hardened_svc.get("init") is True, hardened_name
        assert "ALL" in hardened_svc.get("cap_drop", []), hardened_name
        assert "no-new-privileges:true" in hardened_svc.get("security_opt", []), hardened_name
        assert hardened_svc.get("pids_limit") in (256, 512), hardened_name
        assert hardened_svc.get("stop_grace_period") == "30s", hardened_name
    assert "alertmanager_data:/alertmanager" in services["alertmanager"].get("volumes", [])
    assert (
        "${TIER0_DATA_ROOT:-${HOME}/sota-data}/live/manifests:/sota-data/live/manifests:ro"
        in services["telemetry-exporter"].get("volumes", [])
    )
    telem_deps = services["telemetry-exporter"].get("depends_on", {})
    assert isinstance(telem_deps, dict)
    assert telem_deps.get("mlflow") == {"condition": "service_healthy"}
    assert "loki" in telem_deps

    raw_text = compose_path.read_text(encoding="utf-8")
    assert "/sota-data" in raw_text
    assert "/mnt/z/sota-data" not in raw_text
    for bad in ("sk-", "PK", "AKIA", "-----BEGIN"):
        assert bad not in raw_text

    for svc_name, svc in services.items():
        for port_entry in svc.get("ports", []):
            host_container = str(port_entry).split(":")
            for bad_port in LIVE_PORTS:
                assert bad_port not in host_container, (
                    f"{svc_name} binds forbidden live port {bad_port}"
                )

    finos_svc = services["finos-workspace"]
    assert "command" in finos_svc and finos_svc["command"], "finos-workspace must declare a command"
    assert all(":6900" not in str(p) for p in finos_svc.get("ports", [])), (
        "finos-workspace must not collide with WSL2 tier0-openbb-backend :6900"
    )
    # Exact release tags (optionally digest-pinned), never floating tags, so Dependabot
    # docker-compose minor/patch bumps stay green without hand-editing test pins (ADR-0032).
    assert re.fullmatch(
        r"caddy:\d+\.\d+\.\d+-alpine(?:@sha256:[0-9a-f]{64})?",
        services["tearsheets"]["image"],
    ), services["tearsheets"]["image"]
    assert re.fullmatch(
        r"otel/opentelemetry-collector-contrib:\d+\.\d+\.\d+(?:@sha256:[0-9a-f]{64})?",
        services["telemetry-exporter"]["image"],
    ), services["telemetry-exporter"]["image"]
    assert re.fullmatch(
        r"prom/prometheus:v\d+\.\d+\.\d+(?:@sha256:[0-9a-f]{64})?",
        services["prometheus"]["image"],
    ), services["prometheus"]["image"]
    assert re.fullmatch(
        r"grafana/grafana:\d+\.\d+\.\d+(?:@sha256:[0-9a-f]{64})?",
        services["grafana"]["image"],
    ), services["grafana"]["image"]
    assert (
        "./prometheus_rules.yml:/etc/prometheus/prometheus_rules.yml:ro"
        in services["prometheus"]["volumes"]
    )

    ntfy_svc = services["ntfy"]
    assert re.fullmatch(
        r"binwiederhier/ntfy:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", ntfy_svc["image"]
    ), ntfy_svc["image"]
    assert ntfy_svc["profiles"] == ["alerting"]
    assert ntfy_svc["ports"] == ["127.0.0.1:18090:8090"]
    assert ntfy_svc["cpus"] == "0.25"
    assert ntfy_svc["mem_limit"] == "128m"
    assert ntfy_svc["restart"] == "unless-stopped"

    loki_svc = services["loki"]
    assert re.fullmatch(r"grafana/loki:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", loki_svc["image"]), (
        loki_svc["image"]
    )
    assert loki_svc["ports"] == ["127.0.0.1:3100:3100"]
    assert loki_svc["cpus"] == "0.5"
    assert loki_svc["mem_limit"] == "512m"
    assert "./loki-config.yaml:/etc/loki/local-config.yaml:ro" in loki_svc["volumes"]
    assert loki_svc["restart"] == "unless-stopped"

    valkey_svc = services["valkey"]
    assert re.fullmatch(r"valkey/valkey:9\.2\.1-alpine@sha256:[0-9a-f]{64}", valkey_svc["image"]), (
        valkey_svc["image"]
    )
    assert valkey_svc["profiles"] == ["streaming"]
    assert valkey_svc["ports"] == ["127.0.0.1:6379:6379"]
    assert valkey_svc["cpus"] == "0.5"
    assert valkey_svc["mem_limit"] == "256m"
    assert valkey_svc["user"] == "999:1000"
    assert valkey_svc["restart"] == "unless-stopped"

    ibkr_compose = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.ibkr-paper.yml").read_text(encoding="utf-8")
    )
    assert ibkr_compose.get("name") == "ibkr-paper"
    ibkr_svc = ibkr_compose["services"]["ibkr-paper"]
    assert ibkr_svc.get("init") is True
    assert "no-new-privileges:true" in ibkr_svc.get("security_opt", [])
    assert ibkr_svc.get("pids_limit") == 256
    assert ibkr_svc.get("stop_grace_period") == "30s"
    ibkr_hc = " ".join(str(x) for x in ibkr_svc["healthcheck"]["test"])
    assert ":0FA2" in ibkr_hc and "/proc/net/tcp" in ibkr_hc and "/proc/net/tcp6" in ibkr_hc

    am_svc = services["alertmanager"]
    # Exact release tag (optionally digest-pinned), never a floating tag such as latest or v0.
    assert re.fullmatch(
        r"prom/alertmanager:v\d+\.\d+\.\d+(?:@sha256:[0-9a-f]{64})?", am_svc["image"]
    ), am_svc["image"]
    assert am_svc["profiles"] == ["alerting"]
    assert am_svc["cpus"] == "0.25"
    assert am_svc["mem_limit"] == "128m"
    assert am_svc["ports"] == ["127.0.0.1:19093:9093"]
    assert "GOMAXPROCS=1" in am_svc["environment"]
    assert "./alertmanager.yml:/etc/alertmanager/alertmanager.yml:ro" in am_svc["volumes"]
    assert "ntfy" in am_svc.get("depends_on", [])
    assert am_svc["restart"] == "unless-stopped"

    grafana_env = [str(item) for item in services["grafana"].get("environment", [])]
    assert "GF_LIVE_MAX_CONNECTIONS=64" in grafana_env
    disabled_line = next(e for e in grafana_env if e.startswith("GF_PLUGINS_DISABLE_PLUGINS="))
    disabled_plugins = {
        tok.strip() for tok in disabled_line.split("=", 1)[1].split(",") if tok.strip()
    }
    assert "loki" not in disabled_plugins
    assert {"tempo", "grafana-pyroscope-datasource"}.issubset(disabled_plugins)

    # Loopback-only host ports for unauthenticated local services (xerj/grafana/loki/ntfy/valkey).
    for local_svc in ("xerj", "grafana", "loki", "ntfy", "valkey"):
        svc_ports = services[local_svc].get("ports", [])
        assert svc_ports and all(str(p).startswith("127.0.0.1:") for p in svc_ports), (
            f"{local_svc} must bind host ports strictly to 127.0.0.1: {svc_ports}"
        )

    # D6 exact tag-pin enforcement for docker/Dockerfile.xerj (alpine + XERJ_VERSION + sha256).
    xerj_df = (REPO_ROOT / "docker" / "Dockerfile.xerj").read_text(encoding="utf-8")
    xerj_froms = re.findall(r"(?m)^FROM\s+(\S+)", xerj_df)
    assert len(xerj_froms) >= 2, f"Expected multi-stage alpine FROM lines, got: {xerj_froms}"
    for img in xerj_froms:
        assert re.fullmatch(r"alpine:\d+\.\d+\.\d+(?:@sha256:[0-9a-f]{64})?", img), (
            f"docker/Dockerfile.xerj must pin exact alpine tag (never latest): {img}"
        )
    xerj_ver_match = re.search(r"(?m)^ARG\s+XERJ_VERSION=(\S+)\s*$", xerj_df)
    assert xerj_ver_match is not None, "docker/Dockerfile.xerj missing ARG XERJ_VERSION"
    xerj_ver = xerj_ver_match.group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?", xerj_ver), (
        f"docker/Dockerfile.xerj XERJ_VERSION must pin exact semver/rc tag: {xerj_ver}"
    )
    assert len(re.findall(r"expected_sha=[0-9a-f]{64}", xerj_df)) >= 2, (
        "docker/Dockerfile.xerj must pin amd64 and arm64 SHA-256 digests"
    )

    for rel in (
        "docker/Dockerfile.ibkr-paper",
        "docker/Dockerfile.research",
        "docker/Dockerfile.sandbox",
        "docker/Dockerfile.xerj",
        "docker/prometheus.yml",
        "docker/prometheus_rules.yml",
        "docker/alertmanager.yml",
        "docker/loki-config.yaml",
        "docker/dagster.yaml",
        "docker/grafana/dashboards/tier0-sota-observability.json",
        "docker/grafana/provisioning/datasources/prometheus.yml",
        "docker/grafana/provisioning/datasources/loki.yml",
        "docker/grafana/provisioning/dashboards/provider.yml",
        "docker/systemd/tier0-marimo-workbench.service",
    ):
        assert (REPO_ROOT / rel).is_file(), f"Missing docker asset {rel}"

    loki_cfg = yaml.safe_load((REPO_ROOT / "docker" / "loki-config.yaml").read_text("utf-8"))
    assert loki_cfg["auth_enabled"] is False
    assert loki_cfg["limits_config"]["allow_structured_metadata"] is True
    assert loki_cfg["schema_config"]["configs"][0]["schema"] == "v13"

    loki_ds = yaml.safe_load(
        (REPO_ROOT / "docker" / "grafana" / "provisioning" / "datasources" / "loki.yml").read_text(
            "utf-8"
        )
    )
    assert loki_ds["datasources"][0]["type"] == "loki"
    assert loki_ds["datasources"][0]["url"] == "http://loki:3100"

    otel_cfg = yaml.safe_load(
        (REPO_ROOT / "docker" / "otel-collector-config.yaml").read_text("utf-8")
    )
    assert otel_cfg["receivers"]["otlp"]["protocols"]["http"]["include_metadata"] is True
    assert otel_cfg["processors"]["batch/mlflow"]["metadata_keys"] == [
        "x-mlflow-experiment-id",
        "x-mlflow-run-id",
    ]
    mlflow_exp = otel_cfg["exporters"]["otlp_http/mlflow"]
    assert mlflow_exp["traces_endpoint"] == "http://mlflow:5000/v1/traces"
    assert mlflow_exp["tls"]["insecure"] is True
    assert mlflow_exp["headers"]["x-mlflow-experiment-id"] == "0"
    assert mlflow_exp["auth"]["authenticator"] == "headers_setter/mlflow"
    assert "headers_setter/mlflow" in otel_cfg["extensions"]
    assert "headers_setter/mlflow" in otel_cfg["service"]["extensions"]
    traces_pipe = otel_cfg["service"]["pipelines"]["traces"]
    assert traces_pipe["receivers"] == ["otlp"]
    assert traces_pipe["processors"] == ["memory_limiter", "batch/mlflow"]
    assert traces_pipe["exporters"] == ["otlp_http/mlflow"]
    logs_pipe = otel_cfg["service"]["pipelines"]["logs"]
    assert "filelog" in logs_pipe["receivers"] and "otlp" in logs_pipe["receivers"]
    assert "resource/filelog" in logs_pipe["processors"]
    assert "otlp_http/loki" in logs_pipe["exporters"]
    assert otel_cfg["exporters"]["otlp_http/loki"]["endpoint"] == "http://loki:3100/otlp"
    assert "/sota-data/live/manifests/*.log" in otel_cfg["receivers"]["filelog"]["include"]
    assert otel_cfg["processors"]["resource/filelog"]["attributes"] == [
        {"key": "service.name", "value": "tier0-paper-farm", "action": "insert"}
    ]

    prom_cfg = yaml.safe_load((REPO_ROOT / "docker" / "prometheus.yml").read_text("utf-8"))
    assert "/etc/prometheus/prometheus_rules.yml" in prom_cfg.get("rule_files", [])
    assert prom_cfg["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == [
        "alertmanager:9093"
    ]

    rules_raw = (REPO_ROOT / "docker" / "prometheus_rules.yml").read_text("utf-8")
    rules_doc = yaml.safe_load(rules_raw)
    rule_names = {
        r["alert"]
        for grp in rules_doc.get("groups", [])
        for r in grp.get("rules", [])
        if "alert" in r
    }
    record_names = {
        r["record"]
        for grp in rules_doc.get("groups", [])
        for r in grp.get("rules", [])
        if "record" in r
    }
    assert {
        "tier0:gen_ai_client_cost_usd_last_24h",
        "tier0:gen_ai_client_token_usage_last_24h",
        "tier0:gen_ai_eval_series_present_24h",
    }.issubset(record_names)
    assert {
        "Tier0DailyDrawdownBreakerTripped",
        "Tier0PaperTelemetryOrExecutionDown",
        "Tier0PaperTcaEnvelopeBreach",
        "Tier0LiveUnprotectedSharesDetected",
        "Tier0LiveExtendedHoursUnprotected",
    }.issubset(rule_names)

    am_raw = (REPO_ROOT / "docker" / "alertmanager.yml").read_text("utf-8")
    for bad in ("sk-", "PK", "AKIA", "-----BEGIN", "hooks.slack.com", "https://"):
        assert bad not in am_raw
    am_doc = yaml.safe_load(am_raw)
    assert am_doc["route"]["receiver"] == "tier0-ntfy-local"
    assert [r["name"] for r in am_doc["receivers"]] == ["tier0-ntfy-local"]
    ntfy_wh = am_doc["receivers"][0]["webhook_configs"][0]
    assert ntfy_wh["url"] == "http://ntfy:8090/tier0-alerts?template=alertmanager"
    assert ntfy_wh["send_resolved"] is True
    assert any(
        'lane="live"' in (route.get("matchers") or []) for route in am_doc["route"]["routes"]
    )


def test_grand_reset_scripts_ps1_ast_dryrun_and_wsl_safety() -> None:
    gr_dir = REPO_ROOT / "scripts" / "grand_reset"
    ps1_files = sorted(gr_dir.glob("*.ps1"))
    expected_ps1 = {
        "00_clean_disk_z_and_agy_reset.ps1",
        "01_disk_z_and_wsl_setup.ps1",
        "02_runtimes_agy_orca_setup.ps1",
        "03_hosted_stack_tv_paper.ps1",
        "verify_grand_reset.ps1",
    }
    assert {p.name for p in ps1_files} == expected_ps1

    pwsh_exe = _resolve_pwsh_exe()
    if os.name == "nt":
        assert pwsh_exe is not None
    if pwsh_exe is not None:
        ps_script = (
            "$ErrorActionPreference='Stop'; "
            "foreach($f in @(" + ",".join(f"'{p}'" for p in ps1_files) + ")){"
            "$tok=$null; $err=$null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile($f,[ref]$tok,[ref]$err);"
            'if($err.Count -gt 0){ throw "Parse error in $f" }}'
        )
        proc = subprocess.run(
            [pwsh_exe, "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    for p in ps1_files:
        txt = p.read_text(encoding="utf-8")
        assert all(port in txt for port in LIVE_PORTS), f"{p.name} missing live-port guard"
        if p.name != "verify_grand_reset.ps1":
            assert "DryRun" in txt, f"{p.name} missing -DryRun switch"
            if os.name == "nt" and pwsh_exe is not None:
                dry = subprocess.run(
                    [
                        pwsh_exe,
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(p),
                        "-DryRun",
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert dry.returncode == 0, f"{p.name} -DryRun failed: {dry.stderr or dry.stdout}"

    wsl_sh = (gr_dir / "01_wsl_bootstrap.sh").read_text(encoding="utf-8")
    for forbidden in ("mkfs", "rm -rf /mnt/z", "wsl --shutdown"):
        assert forbidden not in wsl_sh
    assert all(port in wsl_sh for port in LIVE_PORTS)

    verify_gr_txt = (gr_dir / "verify_grand_reset.ps1").read_text(encoding="utf-8")
    assert "tools_count -eq 12" in verify_gr_txt
    assert "tools=$McpToolsCount/12" in verify_gr_txt
    assert '("(?-i:" + "CLEAN" + " LIVE)")' in verify_gr_txt
    assert (
        "Select-String -Path $ScanTargets.ToArray() -Pattern $LegacyRegex"
        " -ErrorAction SilentlyContinue"
    ) in verify_gr_txt
    assert "-Pattern $LegacyRegex -CaseSensitive" not in verify_gr_txt
    check_ps1_txt = (REPO_ROOT / "scripts" / "check.ps1").read_text(encoding="utf-8")
    assert "tools_count -ne 12" in check_ps1_txt
    assert "(12/12 tools OK)" in check_ps1_txt


def test_verify_grand_reset_legacy_regex_behavior(tmp_path: Path) -> None:
    """Scope case sensitivity strictly to CLEAN LIVE while keeping other legacy markers CI."""
    verify_ps1 = REPO_ROOT / "scripts" / "grand_reset" / "verify_grand_reset.ps1"
    verify_txt = verify_ps1.read_text(encoding="utf-8")

    block_match = re.search(
        r"\$LegacyRegex\s*=\s*\[string\]::Join\(\"\|\",\s*@\((.*?)\)\)",
        verify_txt,
        re.DOTALL,
    )
    assert block_match is not None, "Failed to locate $LegacyRegex in verify_grand_reset.ps1"

    parts: list[str] = []
    for raw_line in block_match.group(1).splitlines():
        line = raw_line.strip().rstrip(",")
        if not line:
            continue
        literals = re.findall(r'"([^"]*)"', line)
        assert literals, f"Unexpected $LegacyRegex entry: {raw_line!r}"
        parts.append("".join(literals))
    legacy_pattern = "|".join(parts)
    assert legacy_pattern == (
        "tier0-quant(?!-falsification)|(?-i:CLEAN LIVE)|"
        "sota-live-tv-harness|sota_compounding_1000rpm_harness"
    )

    negative_cases: dict[str, str] = {
        "neg_clean_live_lower.txt": "advance only on clean live evidence",
        "neg_clean_live_title.txt": "Consecutive Clean Live round trips",
        "neg_clean_live_mixed_a.txt": "CLEAN live session",
        "neg_clean_live_mixed_b.txt": "clean LIVE session",
        "neg_tier0_quant_falsif_lower.txt": "tier0-quant-falsification",
        "neg_tier0_quant_falsif_upper.txt": "TIER0-QUANT-FALSIFICATION",
    }
    positive_cases: dict[str, str] = {
        "pos_clean_live_upper.txt": "legacy CLEAN LIVE banner",
        "pos_tv_harness_upper.txt": "SOTA-LIVE-TV-HARNESS",
        "pos_tv_harness_lower.txt": "sota-live-tv-harness",
        "pos_tv_harness_mixed.txt": "Sota-Live-Tv-Harness",
        "pos_tier0_quant_upper.txt": "TIER0-QUANT",
        "pos_tier0_quant_lower.txt": "tier0-quant",
        "pos_compounding_upper.txt": "SOTA_COMPOUNDING_1000RPM_HARNESS",
        "pos_compounding_lower.txt": "sota_compounding_1000rpm_harness",
    }

    compiled = re.compile(legacy_pattern, re.IGNORECASE)
    for name, text in negative_cases.items():
        assert compiled.search(text) is None, f"Python regex unexpectedly matched {name}: {text!r}"
    for name, text in positive_cases.items():
        assert compiled.search(text) is not None, f"Python regex failed to match {name}: {text!r}"

    merit_path = REPO_ROOT / "src" / "tier0_sota" / "live" / "merit.py"
    merit_txt = merit_path.read_text(encoding="utf-8")
    assert "clean live" in merit_txt
    assert compiled.search(merit_txt) is None, (
        "merit.py lowercase prose must not trigger $LegacyRegex"
    )

    pwsh_exe = _resolve_pwsh_exe()
    if os.name == "nt":
        assert pwsh_exe is not None
    if pwsh_exe is not None:
        all_cases = {**negative_cases, **positive_cases}
        for name, text in all_cases.items():
            (tmp_path / name).write_text(text + "\n", encoding="utf-8")

        ps_cmd = (
            "$ErrorActionPreference='Stop'; "
            "$tok=$null; $err=$null; "
            "$ast=[System.Management.Automation.Language.Parser]::ParseFile("
            f"'{verify_ps1}',[ref]$tok,[ref]$err); "
            "if($err.Count -gt 0){ throw 'AST parse errors' }; "
            "$assign=$ast.FindAll({ param($n) "
            "$n -is [System.Management.Automation.Language.AssignmentStatementAst] "
            "-and $n.Left.Extent.Text -eq '$LegacyRegex' }, $true) | Select-Object -First 1; "
            "if($null -eq $assign){ throw 'Missing $LegacyRegex assignment' }; "
            "Invoke-Expression $assign.Extent.Text; "
            "$out=@{}; "
            f"foreach($f in Get-ChildItem -LiteralPath '{tmp_path}' -File){{ "
            "$out[$f.Name]=@(Select-String -LiteralPath $f.FullName "
            "-Pattern $LegacyRegex).Count }; "
            f"$out['__merit_py__']=@(Select-String -LiteralPath '{merit_path}' "
            "-Pattern $LegacyRegex).Count; "
            "$out | ConvertTo-Json -Compress"
        )
        proc = subprocess.run(
            [pwsh_exe, "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        counts = json.loads(proc.stdout)
        assert counts["__merit_py__"] == 0, counts
        for name in negative_cases:
            assert counts[name] == 0, f"pwsh Select-String unexpectedly matched {name}: {counts}"
        for name in positive_cases:
            assert counts[name] == 1, f"pwsh Select-String failed to match {name}: {counts}"


def test_preflight_resume_kit_scripts_and_playbook() -> None:
    ps1_path = REPO_ROOT / "scripts" / "preflight_resume.ps1"
    sh_path = REPO_ROOT / "scripts" / "preflight_resume.sh"
    playbook_path = REPO_ROOT / "docs" / "POST_RESTART_RESUME_PLAYBOOK.md"

    assert ps1_path.is_file(), "Missing scripts/preflight_resume.ps1"
    assert sh_path.is_file(), "Missing scripts/preflight_resume.sh"
    assert playbook_path.is_file(), "Missing docs/POST_RESTART_RESUME_PLAYBOOK.md"

    ps1_txt = ps1_path.read_text(encoding="utf-8")
    for token in (
        "-Reconcile",
        "-CleanLegacyLocked",
        "-Json",
        "Noesis-SOTA",
        "tier0-duckdb-ui",
        "tier0-openbb-backend",
        "tier0-ollama-docker-bridge",
        "tier0-openbb-docker-bridge",
        "otelcol_",
        "Caddy",
        "06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2",
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847",
        "seathatflowsinourveins/noesis",
        "workstation_preflight_resume_manifest.json",
        "tier0.workstation-preflight-resume.v1",
        "finish_post_restart_cleanup.ps1",
    ):
        assert token in ps1_txt, f"preflight_resume.ps1 missing required token {token!r}"
    assert "marimo-workbench" not in ps1_txt
    assert "127.0.0.1:12718" not in ps1_txt
    assert "tier0-marimo-workbench.service" not in ps1_txt
    assert all(port in ps1_txt for port in LIVE_PORTS)
    for forbidden in ("wsl --shutdown", "Restart-Computer", "Stop-Computer"):
        assert forbidden not in ps1_txt

    pwsh_exe = _resolve_pwsh_exe()
    if os.name == "nt":
        assert pwsh_exe is not None
    if pwsh_exe is not None:
        ast_cmd = (
            "$ErrorActionPreference='Stop'; "
            "$tok=$null; $err=$null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile("
            f"'{ps1_path}',[ref]$tok,[ref]$err); "
            "if($err.Count -gt 0){ throw ($err | Out-String) }"
        )
        proc = subprocess.run(
            [pwsh_exe, "-NoProfile", "-Command", ast_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"preflight_resume.ps1 AST error: {proc.stderr or proc.stdout}"

    sh_bytes = sh_path.read_bytes()
    assert b"\r\n" not in sh_bytes, "scripts/preflight_resume.sh must use LF line endings"
    sh_txt = sh_bytes.decode("utf-8")
    assert sh_txt.startswith("#!/usr/bin/env bash\n")
    for token in (
        "--reconcile",
        "--json",
        "Noesis-SOTA",
        "tier0-duckdb-ui",
        "tier0-openbb-backend",
        "tier0-ollama-docker-bridge",
        "tier0-openbb-docker-bridge",
        "otelcol_",
        "caddy",
        "06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2",
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847",
        "seathatflowsinourveins/noesis",
        "workstation_preflight_resume_manifest.json",
        "tier0.workstation-preflight-resume.v1",
        "WSL_AGY_MCP_PATH",
        "scope=wsl2_agy",
        "orca_wsl_runtime_readiness",
        "orca_not_installed_ci_skip",
        "browser.headless.v1",
    ):
        assert token in sh_txt, f"preflight_resume.sh missing required token {token!r}"
    assert "marimo-workbench" not in sh_txt
    assert "127.0.0.1:12718" not in sh_txt
    assert "tier0-marimo-workbench.service" not in sh_txt
    assert "^[23][0-9][0-9]$" not in sh_txt
    assert '"$code" == "200"' in sh_txt and '"$epcode" == "200"' in sh_txt
    assert "http://127.0.0.1:18080/dashboard" in sh_txt
    assert "http://127.0.0.1:19090/-/ready" in sh_txt
    assert 'obb_code" == "200"' in sh_txt and "widgets_http=" in sh_txt
    assert "-lt 400" not in ps1_txt
    assert "-eq 200" in ps1_txt and "-MaximumRedirection 0" in ps1_txt
    assert "http://127.0.0.1:18080/dashboard" in ps1_txt
    assert "http://127.0.0.1:19090/-/ready" in ps1_txt
    loc_fn_m = re.search(
        r"function Invoke-PortalProbes\s*\{(.*?)^\}",
        ps1_txt,
        flags=re.DOTALL | re.MULTILINE,
    )
    assert loc_fn_m is not None
    assert "http://127.0.0.1:16900/widgets.json" in loc_fn_m.group(1)
    assert "widgets=$obbWidgets widgets_http=$obbCode" in loc_fn_m.group(1)
    assert "ConvertFrom-Json -NoEnumerate" in loc_fn_m.group(1)
    assert '$wRaw.StartsWith("{")' in loc_fn_m.group(1)
    loc_catch_m = re.search(
        r"\}\s*catch\s*\{(.*?^\s{8}\})",
        loc_fn_m.group(1),
        flags=re.DOTALL | re.MULTILINE,
    )
    assert loc_catch_m is not None
    assert "$ok = $false" in loc_catch_m.group(1) and "$ok = $true" not in loc_catch_m.group(1)
    ext_fn_m = re.search(
        r"function Invoke-ExtendedPortalProbes\s*\{(.*?)^\}",
        ps1_txt,
        flags=re.DOTALL | re.MULTILINE,
    )
    assert ext_fn_m is not None
    ext_catch_m = re.search(
        r"\}\s*catch\s*\{(.*?^\s{8}\})",
        ext_fn_m.group(1),
        flags=re.DOTALL | re.MULTILINE,
    )
    assert ext_catch_m is not None
    assert "$ok = $false" in ext_catch_m.group(1) and "$ok = $true" not in ext_catch_m.group(1)

    import configparser

    openbb_unit_path = REPO_ROOT / "ops" / "systemd" / "tier0-openbb-backend.service"
    openbb_unit_raw = openbb_unit_path.read_bytes()
    assert b"\r\n" not in openbb_unit_raw, "ops/systemd/tier0-openbb-backend.service must use LF"
    openbb_unit = openbb_unit_raw.decode("utf-8")
    openbb_cfg = configparser.ConfigParser(strict=False, interpolation=None)
    openbb_cfg.optionxform = lambda optionstr: optionstr
    openbb_cfg.read_string(openbb_unit)
    assert openbb_cfg["Service"]["WorkingDirectory"] == "~"
    assert openbb_cfg["Install"]["WantedBy"] == "multi-user.target"
    exec_pre = openbb_cfg["Service"]["ExecStartPre"]
    exec_start = openbb_cfg["Service"]["ExecStart"]
    exec_pre_active = "\n".join(
        re.sub(r"\s+#.*$", "", line)
        for line in exec_pre.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    exec_start_active = "\n".join(
        re.sub(r"\s+#.*$", "", line)
        for line in exec_start.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    assert "/usr/bin/true" not in exec_pre_active and "/bin/true" not in exec_pre_active
    assert "/usr/bin/true" not in exec_start_active and "/bin/true" not in exec_start_active
    assert not re.search(r"\bexit\b(?!\s+1\b)", exec_pre_active)
    assert not re.search(r"(?:^|[;&|]\s*)true(?:\s|$)", exec_pre_active)
    assert not re.search(r"\bexit\b(?!\s+1\b)", exec_start_active)
    assert not re.search(r"(?:^|[;&|]\s*)true(?:\s|$)", exec_start_active)
    assert "sha256sum --check --status" in exec_pre_active
    assert "echo" not in exec_pre_active
    assert "|| true" not in exec_pre_active and "|| true" not in exec_start_active
    assert "set -euo pipefail" in exec_pre_active and "set -euo pipefail" in exec_start_active
    assert "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" in exec_pre_active
    assert ":9223" in exec_pre_active and all(f":{port}" in exec_pre_active for port in LIVE_PORTS)
    assert "uvicorn" in exec_start_active and ".venv/bin/" in exec_start_active
    assert '--app-dir "$${repo_root}/src"' in exec_start_active
    assert "tier0_sota.openbb_backend.main:app --host 127.0.0.1 --port 16900" in exec_start_active
    openbb_active_lines = "\n".join(
        re.sub(r"\s+#.*$", "", ln)
        for ln in openbb_unit.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    )
    assert "Environment=LIVE_EXECUTION_ENABLED=false" in openbb_active_lines
    assert "LIVE_EXECUTION_ENABLED=false" in exec_start_active
    assert "LIVE_EXECUTION_ENABLED=true" not in openbb_unit
    assert "%h" not in openbb_unit
    assert "openbb-tier0-backend" not in openbb_unit
    assert "16902" not in openbb_unit
    sa_exe = shutil.which("systemd-analyze")
    if os.name != "nt" and sa_exe is not None:
        sa = subprocess.run(
            [sa_exe, "verify", "--man=no", str(openbb_unit_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sa.returncode == 0, sa.stdout + sa.stderr

    marimo_unit = (REPO_ROOT / "docker" / "systemd" / "tier0-marimo-workbench.service").read_text(
        encoding="utf-8"
    )
    for tok in (
        "mise/shims",
        "uv tool run",
        "marimo[sql]==0.26.0",
        "--host 127.0.0.1",
        "--port 12718",
        "--no-token",
        "LIVE_EXECUTION_ENABLED=false",
        "PAPER_ONLY=true",
        "MemoryMax=",
        "CPUQuota=",
        "WantedBy=default.target",
    ):
        assert tok in marimo_unit, f"tier0-marimo-workbench.service missing {tok!r}"
    assert "--token-password-file" not in marimo_unit
    assert "marimo_token" not in marimo_unit
    assert "WorkingDirectory=%h/noesis/docker/marimo" in marimo_unit
    assert '"$${TIER0_REPO_ROOT:-$$HOME/noesis}/docker/marimo/scratchpad.py"' in marimo_unit
    assert "/mnt/z/" not in marimo_unit
    assert "tier0_sota_workbench.py" not in marimo_unit
    assert "--with altair" not in marimo_unit
    assert "User=" not in marimo_unit
    assert all(port in marimo_unit for port in LIVE_PORTS)
    assert all(port in sh_txt for port in LIVE_PORTS)
    for forbidden in ("mkfs", "rm -rf /mnt/z", "wsl --shutdown"):
        assert forbidden not in sh_txt

    bash_exe = shutil.which("bash")
    if bash_exe is not None and not bash_exe.lower().endswith("\\system32\\bash.exe"):
        bash_proc = subprocess.run(
            [bash_exe, "-n", str(sh_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bash_proc.returncode == 0, f"bash -n failed: {bash_proc.stderr or bash_proc.stdout}"

    shellcheck_exe = shutil.which("shellcheck")
    if shellcheck_exe is not None:
        sc_proc = subprocess.run(
            [shellcheck_exe, str(sh_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sc_proc.returncode == 0, f"shellcheck failed: {sc_proc.stderr or sc_proc.stdout}"

    playbook_txt = playbook_path.read_text(encoding="utf-8")
    for token in (
        "just resume",
        "just preflight",
        "AGENTS.md",
        "LLM_HARNESS_MANIFEST.json",
        "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
        "workstation_preflight_resume_manifest.json",
        "codebase-memory",
        "XERJ",
        "sim-backtest",
        "paper",
        "half-auto-tv",
        "live",
        "finish_post_restart_cleanup.ps1",
        "gh auth refresh",
        "just orca-doctor",
        "clean_legacy_hooks.sh",
        "127.0.0.1:16900",
        "http://127.0.0.1:6900/",
        "17/17",
        "GRAND_RESET_WSL_HYGIENE_ROLLOUT_RUNBOOK.md",
    ):
        assert token in playbook_txt, f"POST_RESTART_RESUME_PLAYBOOK.md missing {token!r}"
    assert not BANNED_IMPORT_RE.search(playbook_txt)
    assert not LIVE_ENABLE_RE.search(playbook_txt)

    tailscale_ps1 = (
        REPO_ROOT / "scripts" / "remote" / "setup_noesis_windows_tailscale_serve.ps1"
    ).read_text(encoding="utf-8")
    tcp_block = re.search(
        r"\$TcpServePortMap\s*=\s*\[ordered\]@\{([^}]*)\}", tailscale_ps1, re.DOTALL
    )
    https_block = re.search(
        r"\$HttpsServePortMap\s*=\s*\[ordered\]@\{([^}]*)\}", tailscale_ps1, re.DOTALL
    )
    assert tcp_block is not None and https_block is not None
    tcp_active_lines = "\n".join(re.sub(r"#.*$", "", ln) for ln in tcp_block.group(1).splitlines())
    https_active_lines = "\n".join(
        re.sub(r"#.*$", "", ln) for ln in https_block.group(1).splitlines()
    )
    tcp_pairs = {int(e): int(i) for e, i in re.findall(r"(\d+)\s*=\s*(\d+)", tcp_active_lines)}
    https_pairs = {int(e): int(i) for e, i in re.findall(r"(\d+)\s*=\s*(\d+)", https_active_lines)}
    served_pairs = {**tcp_pairs, **https_pairs}
    expected_tcp_pairs = {2222: 12222, 6768: 16768}
    expected_https_core = {
        1420: 11420,
        3000: 13000,
        3001: 13001,
        5000: 15000,
        6900: 16900,
        7575: 17575,
        8010: 18010,
        8080: 18080,
        8090: 18090,
        8793: 18793,
        9090: 19090,
    }
    assert tcp_pairs == expected_tcp_pairs
    assert https_pairs in (expected_https_core, {**expected_https_core, 2718: 12718})
    assert all(internal == ext + 10000 for ext, internal in served_pairs.items())
    for ext, internal in sorted(tcp_pairs.items()):
        assert f"TCP {ext} -> 127.0.0.1:{internal}" in playbook_txt
    for ext, internal in sorted(https_pairs.items()):
        if ext == 2718:
            continue
        assert (f"http://127.0.0.1:{ext}" in playbook_txt) or (f":{ext}" in playbook_txt)
        assert str(internal) in playbook_txt
    assert "http://127.0.0.1:8080/dashboard" in playbook_txt
    assert "http://127.0.0.1:9090/-/ready" in playbook_txt
    assert "`13` target endpoints (`2` TCP + `11` HTTPS)" in playbook_txt
    assert "`11` post-retirement HTTPS portals" in playbook_txt
    assert "| 13 | OpenBB Backend (Tailnet / Mac tunnel -> WSL `127.0.0.1:16900`) |" in playbook_txt
    assert "`http://127.0.0.1:6900/`" in playbook_txt
    assert "openbb-backend" in playbook_txt and "openbb-finos-backend" not in playbook_txt
    assert "restic_backup_fresh" in playbook_txt

    rollout_runbook = (REPO_ROOT / "docs" / "GRAND_RESET_WSL_HYGIENE_ROLLOUT_RUNBOOK.md").read_text(
        encoding="utf-8"
    )
    runbook_blocks = re.findall(r"```bash\n(.*?)```", rollout_runbook, flags=re.DOTALL)
    assert len(runbook_blocks) == 14
    assert all('[[ "$-" == *x* ]]' in blk for blk in runbook_blocks)
    runbook_active_code = "\n".join(
        re.sub(r"\s+#.*$", "", line)
        for blk in runbook_blocks
        for line in blk.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    for token in (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847",
        "20261201T034403Z-d079b85d3ee8",
        "tier0-live-supervisor.service",
        "tier0-openbb-backend.service",
        "127.0.0.1:16900",
        "widgets.json",
        "(keys | length) >= 32",
        "verify_mac_marimo_pid",
        "install -m 0444",
        "object_pairs_hook=reject_dup_keys",
        "type(val) is not int",
        "payload_sha256",
        "paper_farm_live_performance_manifest.json.sha256",
        "publication_generation_id",
        "manifests/workstation_preflight_resume_manifest.json",
        "workstation_preflight_resume_manifest.json",
        "paper_farm_live_performance_manifest.json",
        "live_lane_performance_manifest.json",
        "live/manifests/lossless_coverage_manifest.json",
        "manifests/lossless_coverage_manifest.json",
        "manifests/alpaca_pa1_live_automation_status.json",
        "manifests/ibkr_du_4002_live_automation_status.json",
        'pa1.get("inventory_checked_at_utc")',
        'require_zero_int(pa1.get("reconcile_faults")',
        'live_doc.get("paper_only") is not False',
        'validate_lossless_cov(live_cov_doc, "LIVE", False, "live_cov")',
        'validate_lossless_cov(paper_cov_doc, "PAPER", True, "paper_cov")',
        'cov.get("paper_only") is not expected_paper_only',
        'pa1_lane_doc.get("paper_only") is not True',
        'live_sum.get("present") is not True',
        'ibkr_doc.get("worker_active") is not True',
        'ibkr_doc.get("native_submitter_wired") is not True',
        'ibkr_doc.get("heartbeat_utc")',
        'ibkr_doc.get("probe_checked_at_utc")',
        'ibkr_doc.get("worker_heartbeat_utc")',
        (
            'select(.Name == "/docker-grafana-1") | '
            '(.State.Status == "running") and (.State.Health.Status == "healthy")'
        ),
        "docker/marimo/post_alert_sota_cockpit.py",
        r"otel/opentelemetry-collector-contrib:0\.167\.0@sha256:[0-9a-f]{64}",
        "logs/filelog",
        "isinstance(limit_mib, int) and not isinstance(limit_mib, bool)",
        "jq -se",
    ):
        assert token in runbook_active_code, (
            f"GRAND_RESET_WSL_HYGIENE_ROLLOUT_RUNBOOK.md active bash missing {token!r}"
        )
    assert "Rollback" in rollout_runbook
    assert not re.search(r"curl[^\n]*\|\|\s*true", runbook_active_code)
    assert "reports/workstation_preflight_resume_manifest.json" not in rollout_runbook
    assert not re.search(r"/(?:home|Users)/[A-Za-z0-9._-]+", rollout_runbook)
    assert not re.search(r"(?m)^\s*!\s+grep\b", runbook_active_code)
    assert not BANNED_IMPORT_RE.search(rollout_runbook)
    assert not LIVE_ENABLE_RE.search(rollout_runbook)

    # Executable positive & negative fixture checks against extracted Step 5 custody validator
    import hashlib
    import tempfile
    from datetime import UTC, datetime, timedelta

    step5_py_m = re.search(
        r'python3 -I -S - "\$snap_dir" "\$TARGET_SHA" "\$ROLLOUT_START_UTC" <<\'PY\'\n'
        r"(.*?)^PY$",
        rollout_blocks := "\n".join(runbook_blocks),
        flags=re.DOTALL | re.MULTILINE,
    )
    assert step5_py_m is not None
    step5_validator_src = step5_py_m.group(1)
    with tempfile.TemporaryDirectory() as td_raw:
        td = Path(td_raw)
        now_dt = datetime.now(UTC)
        now_iso = now_dt.isoformat()
        start_iso = (now_dt - timedelta(seconds=30)).isoformat()
        target_sha = "a" * 40
        script_bytes = (REPO_ROOT / "scripts" / "preflight_resume.sh").read_bytes()
        (td / "preflight_resume.sh").write_bytes(script_bytes)
        script_sha = hashlib.sha256(script_bytes).hexdigest()
        expected_portal_rows = [
            {"name": "xerj", "url": "http://127.0.0.1:19200/", "ok": True, "status_code": 200},
            {"name": "zensical", "url": "http://127.0.0.1:18010/", "ok": True, "status_code": 200},
            {"name": "mlflow", "url": "http://127.0.0.1:15000/", "ok": True, "status_code": 200},
            {"name": "dagster", "url": "http://127.0.0.1:13000/", "ok": True, "status_code": 200},
            {
                "name": "optuna-dashboard",
                "url": "http://127.0.0.1:18080/dashboard",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "inspect-view",
                "url": "http://127.0.0.1:17575/",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "prometheus",
                "url": "http://127.0.0.1:19090/-/ready",
                "ok": True,
                "status_code": 200,
            },
            {"name": "grafana", "url": "http://127.0.0.1:13001/", "ok": True, "status_code": 200},
            {
                "name": "otel-telemetry",
                "url": "http://127.0.0.1:9464/metrics",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "tearsheets",
                "url": "http://127.0.0.1:18793/",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "finos-workspace",
                "url": "http://127.0.0.1:11420/",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "finos-api",
                "url": "http://127.0.0.1:8000/health",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "openbb-backend",
                "url": "http://127.0.0.1:16900/",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "duckdb-ui",
                "url": "http://127.0.0.1:4213/",
                "ok": True,
                "status_code": 200,
            },
            {
                "name": "otel-health",
                "url": "http://127.0.0.1:13133/",
                "ok": True,
                "status_code": 200,
            },
        ]

        def _write_valid_snaps() -> None:
            paper_doc = {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "generated_at_utc": now_iso,
                "paper_only": True,
                "live_execution_enabled": False,
                "publication_generation_id": "pub-gen-1",
                "per_lane": {
                    "ALPACA_PA1": {
                        "account": "ALPACA_PA1",
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "inventory_parity_ok": True,
                        "inventory_parity_reason": "ok",
                        "reconcile_faults": 0,
                        "reconcile_parked_fills_count": 0,
                        "inventory_checked_at_utc": now_iso,
                        "publication_generation_id": "pub-gen-1",
                    }
                },
            }
            canon = json.dumps(
                paper_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            ).encode("utf-8")
            paper_doc["payload_sha256"] = hashlib.sha256(canon).hexdigest()
            paper_raw = (json.dumps(paper_doc, indent=2) + "\n").encode("utf-8")
            paper_sha_hex = hashlib.sha256(paper_raw).hexdigest()
            (td / "paper_farm_live_performance_manifest.json").write_bytes(paper_raw)
            (td / "paper_farm_live_performance_manifest.json.sha256").write_text(
                f"{paper_sha_hex}  paper_farm_live_performance_manifest.json\n",
                encoding="utf-8",
            )
            (td / "workstation_preflight_resume_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "tier0.workstation-preflight-resume.v1",
                        "generated_at_utc": now_iso,
                        "verdict": "PASS",
                        "passed": True,
                        "gates_passed": 17,
                        "gates_total": 17,
                        "portals_healthy": 15,
                        "portals_total": 15,
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "portals": expected_portal_rows,
                        "guard_run": {
                            "attempts": [
                                {
                                    "verdict": "PASS",
                                    "paper_ok": True,
                                    "guard_checkout_sha": target_sha,
                                    "guard_script_sha256": script_sha,
                                    "paper_generated_at_utc": now_iso,
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            (td / "alpaca_pa1_live_automation_status.json").write_text(
                json.dumps(
                    {
                        "schema_version": "tier0.alpaca-paper-lane.v1",
                        "generated_at_utc": now_iso,
                        "account_alias": "ALPACA_PA1",
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "reconcile_status": "OK",
                        "reconcile_caught_up": True,
                        "reconcile_cycle_backlog_remaining": False,
                        "inventory_parity_ok": True,
                        "inventory_parity_reason": "ok",
                        "reconcile_faults": 0,
                        "reconcile_parked_fills_count": 0,
                        "inventory_checked_at_utc": now_iso,
                        "publication_generation_id": "pub-gen-1",
                    }
                ),
                encoding="utf-8",
            )
            (td / "live_lane_performance_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "tier0.live-lane-performance-manifest.v1",
                        "generated_at_utc": now_iso,
                        "account": "ALPACA_LIVE1",
                        "paper_only": False,
                        "live_execution_enabled": False,
                        "all_shares_protected": True,
                        "unprotected_shares_count": 0,
                        "live_summary": {
                            "present": True,
                            "account": "ALPACA_LIVE1",
                            "all_shares_protected": True,
                            "unprotected_shares_count": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (td / "live_lossless_coverage_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "tier0.lossless-coverage.v1",
                        "generated_at_utc": now_iso,
                        "environment": "LIVE",
                        "paper_only": False,
                        "live_execution_enabled": False,
                        "all_shares_protected": True,
                        "complete": True,
                        "session": "RTH",
                        "rate_budget": {"ALPACA_LIVE1": {"max_rpm": 200}},
                        "accounts_not_read": [],
                        "orders_unreadable_accounts": [],
                        "entry_hold_positions": [],
                        "fractional_unprotected_qty": "0",
                        "position_shares_total": 0,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 0,
                        "share_protection_table": [],
                        "unprotected_shares_count": 0,
                    }
                ),
                encoding="utf-8",
            )
            (td / "paper_lossless_coverage_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": "tier0.lossless-coverage.v1",
                        "generated_at_utc": now_iso,
                        "environment": "PAPER",
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "all_shares_protected": True,
                        "complete": True,
                        "session": "RTH",
                        "rate_budget": {
                            "ALPACA_PA1": {"max_rpm": 200},
                            "ALPACA_PA2": {"max_rpm": 200},
                            "ALPACA_PA3": {"max_rpm": 200},
                        },
                        "accounts_not_read": [],
                        "orders_unreadable_accounts": [],
                        "entry_hold_positions": [],
                        "fractional_unprotected_qty": "0",
                        "position_shares_total": 0,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 0,
                        "share_protection_table": [],
                        "unprotected_shares_count": 0,
                    }
                ),
                encoding="utf-8",
            )
            (td / "ibkr_du_4002_live_automation_status.json").write_text(
                json.dumps(
                    {
                        "schema_version": "tier0.ibkr-paper-lane.v1",
                        "generated_at_utc": now_iso,
                        "probe_checked_at_utc": now_iso,
                        "heartbeat_utc": now_iso,
                        "worker_heartbeat_utc": now_iso,
                        "unprotected_shares_count_at_utc": now_iso,
                        "account_alias": "IBKR_DU_4002",
                        "account_id": "DUTEST01",
                        "venue_profile": "IBKR_PAPER_4002",
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "ready": True,
                        "tcp_reachable": True,
                        "worker_active": True,
                        "worker_client_id": 11,
                        "native_submitter_wired": True,
                        "reconnecting": False,
                        "entitlement_fault": False,
                        "last_read_fault": None,
                        "probe_error": None,
                        "native_covered_shares": 0,
                        "enforceable_managed_covered_shares": 0,
                        "synthetic_supervisor_armed": False,
                        "synthetic_exit_route_verified": False,
                        "unprotected_shares_count": 0,
                    }
                ),
                encoding="utf-8",
            )

        _write_valid_snaps()
        ok_res = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_res.returncode == 0, ok_res.stderr or ok_res.stdout

        # Negative 1: boolean False in integer zero field (False == 0 trap) must fail closed
        _write_valid_snaps()
        live_cov = json.loads((td / "live_lossless_coverage_manifest.json").read_text())
        live_cov["unprotected_shares_count"] = False
        (td / "live_lossless_coverage_manifest.json").write_text(json.dumps(live_cov))
        neg1 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert neg1.returncode != 0

        # Negative 2: duplicate JSON keys ("12" then "0") must fail specifically on duplicate key
        _write_valid_snaps()
        (td / "live_lossless_coverage_manifest.json").write_text(
            '{"schema_version":"tier0.lossless-coverage.v1","generated_at_utc":"'
            + now_iso
            + '","environment":"LIVE","paper_only":false,"live_execution_enabled":false,'
            + '"all_shares_protected":true,"complete":true,"session":"RTH",'
            + '"rate_budget":{"ALPACA_LIVE1":{"max_rpm":200}},'
            + '"accounts_not_read":[],"orders_unreadable_accounts":[],"entry_hold_positions":[],'
            + '"fractional_unprotected_qty":"0","position_shares_total":0,'
            + '"natively_protected_shares":0,"synthetically_supervised_shares":0,'
            + '"share_protection_table":[],"unprotected_shares_count":12,'
            + '"unprotected_shares_count":0}'
        )
        neg2 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert neg2.returncode != 0 and "Duplicate JSON key detected" in (neg2.stderr + neg2.stdout)

        # Negative 3: IBKR worker_active=False must fail closed
        _write_valid_snaps()
        ibkr_bad = json.loads((td / "ibkr_du_4002_live_automation_status.json").read_text())
        ibkr_bad["worker_active"] = False
        (td / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_bad))
        neg3 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert neg3.returncode != 0

        # Negative 4: live/manifests/lossless_coverage_manifest with environment="PAPER" fails
        _write_valid_snaps()
        live_cov_p = json.loads((td / "live_lossless_coverage_manifest.json").read_text())
        live_cov_p["environment"] = "PAPER"
        (td / "live_lossless_coverage_manifest.json").write_text(json.dumps(live_cov_p))
        neg4 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert neg4.returncode != 0

        # Negative 5: forged zero paper_farm payload_sha256 fails closed
        _write_valid_snaps()
        pf_bad = json.loads((td / "paper_farm_live_performance_manifest.json").read_text())
        pf_bad["payload_sha256"] = "0" * 64
        pf_raw = (json.dumps(pf_bad, indent=2) + "\n").encode("utf-8")
        pf_sha_hex = hashlib.sha256(pf_raw).hexdigest()
        (td / "paper_farm_live_performance_manifest.json").write_bytes(pf_raw)
        (td / "paper_farm_live_performance_manifest.json.sha256").write_text(
            f"{pf_sha_hex}  paper_farm_live_performance_manifest.json\n",
            encoding="utf-8",
        )
        neg5 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert neg5.returncode != 0

        pinned_now = datetime.now(UTC)
        pinned_iso = pinned_now.isoformat()
        pinned_start_iso = (pinned_now - timedelta(seconds=30)).isoformat()
        pinned_src = step5_validator_src.replace(
            "now_utc = datetime.now(timezone.utc)",
            f"now_utc = datetime.fromisoformat({pinned_iso!r})",
        )
        # Positive wall-clock check + pinned 85.0s/89.5s (< 90.0s) & 90.0s (>= 90.0s)
        _write_valid_snaps()
        ibkr_850 = json.loads((td / "ibkr_du_4002_live_automation_status.json").read_text())
        ibkr_850["worker_heartbeat_utc"] = (datetime.now(UTC) - timedelta(seconds=85.0)).isoformat()
        (td / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_850))
        ok_850 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=step5_validator_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_850.returncode == 0, ok_850.stderr or ok_850.stdout

        _write_valid_snaps()
        ibkr_895 = json.loads((td / "ibkr_du_4002_live_automation_status.json").read_text())
        ibkr_895["worker_heartbeat_utc"] = (pinned_now - timedelta(seconds=89.5)).isoformat()
        (td / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_895))
        ok_895 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=pinned_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_895.returncode == 0, ok_895.stderr or ok_895.stdout

        _write_valid_snaps()
        ibkr_900 = json.loads((td / "ibkr_du_4002_live_automation_status.json").read_text())
        ibkr_900["worker_heartbeat_utc"] = (pinned_now - timedelta(seconds=90.0)).isoformat()
        (td / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_900))
        neg_900 = subprocess.run(
            [sys.executable, "-I", "-S", "-", str(td), target_sha, start_iso],
            input=pinned_src,
            capture_output=True,
            text=True,
            check=False,
        )
        assert neg_900.returncode != 0 and "ibkr.worker_heartbeat_utc" in (
            neg_900.stderr + neg_900.stdout
        )

        # Negative 6..12 (pinned clock): 90.1s stale, +30s future, cid=97,
        # non-ASCII/too-long account_id, stale count_at_utc, unverified managed cov
        for mut_fn, expected_err in (
            (
                lambda d: d.__setitem__(
                    "worker_heartbeat_utc", (pinned_now - timedelta(seconds=90.1)).isoformat()
                ),
                "ibkr.worker_heartbeat_utc",
            ),
            (
                lambda d: d.__setitem__(
                    "worker_heartbeat_utc", (pinned_now + timedelta(seconds=30)).isoformat()
                ),
                "ibkr.worker_heartbeat_utc",
            ),
            (
                lambda d: d.__setitem__("worker_client_id", 97),
                "worker_client_id/account_id/coverage",
            ),
            (
                lambda d: d.__setitem__("account_id", "DU\uff11\uff12\uff13\uff14"),
                "ASCII string",
            ),
            (
                lambda d: d.__setitem__("account_id", "DU123456789012345"),
                "worker_client_id/account_id/coverage",
            ),
            (
                lambda d: d.__setitem__(
                    "unprotected_shares_count_at_utc",
                    (pinned_now - timedelta(seconds=5000)).isoformat(),
                ),
                "ibkr.unprotected_shares_count_at_utc",
            ),
            (
                lambda d: d.__setitem__("enforceable_managed_covered_shares", 10),
                "worker_client_id/account_id/coverage",
            ),
        ):
            _write_valid_snaps()
            ibkr_m = json.loads((td / "ibkr_du_4002_live_automation_status.json").read_text())
            mut_fn(ibkr_m)
            (td / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_m))
            neg_m = subprocess.run(
                [sys.executable, "-I", "-S", "-", str(td), target_sha, pinned_start_iso],
                input=pinned_src,
                capture_output=True,
                text=True,
                check=False,
            )
            assert neg_m.returncode != 0 and expected_err in (neg_m.stderr + neg_m.stdout)

        # Negative 13..18: contradictory coverage records & non-ASCII DU12ß/DU12ı4 trap
        for cov_fname, cov_mut, exp_err in (
            (
                "live_lossless_coverage_manifest.json",
                lambda d: d.__setitem__("complete", False),
                "custody/completeness/readability failed",
            ),
            (
                "live_lossless_coverage_manifest.json",
                lambda d: d.__setitem__("orders_readable", False),
                "orders_readable is not True",
            ),
            (
                "live_lossless_coverage_manifest.json",
                lambda d: d.__setitem__("fractional_unprotected_qty", "0.5"),
                "non-zero fractional_unprotected_qty",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: d.__setitem__("environment", "LIVE"),
                "environment != 'PAPER'",
            ),
        ):
            _write_valid_snaps()
            cov_d = json.loads((td / cov_fname).read_text())
            cov_mut(cov_d)
            (td / cov_fname).write_text(json.dumps(cov_d))
            neg_c = subprocess.run(
                [sys.executable, "-I", "-S", "-", str(td), target_sha, pinned_start_iso],
                input=pinned_src,
                capture_output=True,
                text=True,
                check=False,
            )
            assert neg_c.returncode != 0 and exp_err in (neg_c.stderr + neg_c.stdout)
        for bad_acct in ("DU12\u00df", "DU12\u01314"):
            _write_valid_snaps()
            ibkr_u = json.loads((td / "ibkr_du_4002_live_automation_status.json").read_text())
            ibkr_u["account_id"] = bad_acct
            (td / "ibkr_du_4002_live_automation_status.json").write_text(json.dumps(ibkr_u))
            neg_u = subprocess.run(
                [sys.executable, "-I", "-S", "-", str(td), target_sha, pinned_start_iso],
                input=pinned_src,
                capture_output=True,
                text=True,
                check=False,
            )
            assert neg_u.returncode != 0 and "ASCII string" in (neg_u.stderr + neg_u.stdout)

        # Negative 19..27: R12/R13 coverage age=5s, rate_budget, orders_readable=1,
        # row account check, position_qty vs whole_shares, row fractional_unprotected_qty
        for cov_fname, cov_mut, exp_err in (
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: d.__setitem__(
                    "generated_at_utc", (pinned_now - timedelta(seconds=600)).isoformat()
                ),
                "paper_cov.generated_at_utc",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: d.__setitem__(
                    "generated_at_utc", (pinned_now + timedelta(seconds=30)).isoformat()
                ),
                "paper_cov.generated_at_utc",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: d.__setitem__("rate_budget", {}),
                "rate_budget invalid",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: (
                    d.__setitem__("position_shares_total", 10),
                    d.__setitem__("synthetically_supervised_shares", 10),
                    d.__setitem__(
                        "share_protection_table",
                        [
                            {
                                "account": "ALPACA_PA1",
                                "symbol": "SPY",
                                "orders_readable": 1,
                                "whole_shares": 10,
                                "natively_protected_shares": 0,
                                "synthetically_supervised_shares": 10,
                                "unprotected_shares_count": 0,
                                "position_qty": "10",
                            }
                        ],
                    ),
                ),
                "orders_readable failed",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: (
                    d.__setitem__("position_shares_total", 10),
                    d.__setitem__("synthetically_supervised_shares", 9),
                    d.__setitem__(
                        "share_protection_table",
                        [
                            {
                                "account": "ALPACA_PA1",
                                "symbol": "SPY",
                                "orders_readable": True,
                                "whole_shares": 10,
                                "natively_protected_shares": 0,
                                "synthetically_supervised_shares": 9,
                                "unprotected_shares_count": 1,
                                "position_qty": "10",
                            }
                        ],
                    ),
                ),
                "unprotected_shares_count != 0",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: (
                    d.__setitem__("position_shares_total", 10),
                    d.__setitem__("synthetically_supervised_shares", 10),
                    d.__setitem__(
                        "share_protection_table",
                        [
                            {
                                "account": "ALPACA_PA1",
                                "symbol": "SPY",
                                "orders_readable": True,
                                "whole_shares": 10,
                                "natively_protected_shares": 0,
                                "synthetically_supervised_shares": 10,
                                "unprotected_shares_count": 0,
                                "position_qty": "11",
                            }
                        ],
                    ),
                ),
                "disagrees with whole_shares=10",
            ),
            (
                "paper_lossless_coverage_manifest.json",
                lambda d: (
                    d.__setitem__("position_shares_total", 10),
                    d.__setitem__("synthetically_supervised_shares", 10),
                    d.__setitem__(
                        "share_protection_table",
                        [
                            {
                                "account": "ALPACA_PA1",
                                "symbol": "SPY",
                                "orders_readable": True,
                                "whole_shares": 10,
                                "natively_protected_shares": 0,
                                "synthetically_supervised_shares": 10,
                                "unprotected_shares_count": 0,
                                "fractional_unprotected_qty": "0.5",
                                "position_qty": "10.5",
                            }
                        ],
                    ),
                ),
                "fractional_unprotected_qty non-zero",
            ),
            (
                "live_lossless_coverage_manifest.json",
                lambda d: (
                    d.__setitem__("position_shares_total", 10),
                    d.__setitem__("synthetically_supervised_shares", 10),
                    d.__setitem__(
                        "share_protection_table",
                        [
                            {
                                "account": "ALPACA_PA2",
                                "symbol": "SPY",
                                "orders_readable": True,
                                "whole_shares": 10,
                                "natively_protected_shares": 0,
                                "synthetically_supervised_shares": 10,
                                "unprotected_shares_count": 0,
                                "position_qty": "10",
                            }
                        ],
                    ),
                ),
                "not in ['ALPACA_LIVE1']",
            ),
        ):
            _write_valid_snaps()
            c_bad = json.loads((td / cov_fname).read_text())
            cov_mut(c_bad)
            (td / cov_fname).write_text(json.dumps(c_bad))
            neg_cov = subprocess.run(
                [sys.executable, "-I", "-S", "-", str(td), target_sha, pinned_start_iso],
                input=pinned_src,
                capture_output=True,
                text=True,
                check=False,
            )
            assert neg_cov.returncode != 0 and exp_err in (neg_cov.stderr + neg_cov.stdout)

    # Executable bash fixture check for verify_mac_marimo_pid from Step 1
    if (
        os.name != "nt"
        and bash_exe is not None
        and not bash_exe.lower().endswith("\\system32\\bash.exe")
    ):
        fn_m = re.search(
            r"(verify_mac_marimo_pid\(\) \{.*?^\})",
            rollout_blocks,
            flags=re.DOTALL | re.MULTILINE,
        )
        assert fn_m is not None
        with tempfile.TemporaryDirectory() as bd_raw:
            bd = Path(bd_raw)
            (bd / "ps").write_text(
                '#!/bin/sh\nif [ "$4" = "comm=" ]; then echo "${FAKE_COMM}"; '
                'else echo "${FAKE_ARGS}"; fi\n',
                encoding="utf-8",
            )
            (bd / "lsof").write_text(
                '#!/bin/sh\necho "${FAKE_LSOF}"; exit "${FAKE_LSOF_RC:-0}"\n',
                encoding="utf-8",
            )
            (bd / "ps").chmod(0o755)
            (bd / "lsof").chmod(0o755)
            harness = (
                "set -euo pipefail\n"
                'cockpit_re="${HOME}/Documents/noesis/docker/marimo/post_alert_sota_cockpit\\\\.py"\n'
                + fn_m.group(1)
                + "\nverify_mac_marimo_pid 99999\n"
            )
            fake_home = str(bd / "fakehome")
            good_env = {
                **os.environ,
                "PATH": f"{bd}:{os.environ['PATH']}",
                "HOME": fake_home,
                "FAKE_COMM": "/usr/local/bin/marimo",
                "FAKE_ARGS": (
                    "/usr/local/bin/marimo run "
                    f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py "
                    "--host 127.0.0.1 --port 12736"
                ),
                "FAKE_LSOF": "TCP 127.0.0.1:12736 (LISTEN)",
                "FAKE_LSOF_RC": "0",
            }
            assert (
                subprocess.run([bash_exe, "-c", harness], env=good_env, check=False).returncode == 0
            )
            bad_cmd_env = {
                **good_env,
                "FAKE_COMM": "python3.13",
                "FAKE_ARGS": (
                    "python3.13 other.py marimo run "
                    f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py "
                    "--port 12736"
                ),
            }
            assert (
                subprocess.run([bash_exe, "-c", harness], env=bad_cmd_env, check=False).returncode
                != 0
            )
            bad_lsof_env = {**good_env, "FAKE_LSOF_RC": "2"}
            assert (
                subprocess.run([bash_exe, "-c", harness], env=bad_lsof_env, check=False).returncode
                != 0
            )
            bad_mid_marimo_env = {
                **good_env,
                "FAKE_COMM": "python3.13",
                "FAKE_ARGS": (
                    "python3.13 other.py /bin/marimo run "
                    f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py "
                    "--port 12736"
                ),
            }
            assert (
                subprocess.run(
                    [bash_exe, "-c", harness], env=bad_mid_marimo_env, check=False
                ).returncode
                != 0
            )
            good_uv_env = {
                **good_env,
                "FAKE_COMM": "uv",
                "FAKE_ARGS": (
                    f"/usr/local/bin/uv --directory {fake_home}/Documents/noesis "
                    "run --with marimo marimo run "
                    f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py "
                    "--host 127.0.0.1 --port 12736"
                ),
            }
            assert (
                subprocess.run([bash_exe, "-c", harness], env=good_uv_env, check=False).returncode
                == 0
            )
            bad_dashdash_env = {
                **good_env,
                "FAKE_COMM": "marimo",
                "FAKE_ARGS": (
                    "marimo run --port 12736 /tmp/another.py -- "
                    f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"
                ),
            }
            assert (
                subprocess.run(
                    [bash_exe, "-c", harness], env=bad_dashdash_env, check=False
                ).returncode
                != 0
            )
            good_py_m_env = {
                **good_env,
                "FAKE_COMM": "python3.13",
                "FAKE_ARGS": (
                    "python3.13 -m marimo run --port 12736 "
                    f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"
                ),
            }
            assert (
                subprocess.run([bash_exe, "-c", harness], env=good_py_m_env, check=False).returncode
                == 0
            )
            for bad_py_flag in ("-cpass", "-mthis"):
                bad_py_env = {
                    **good_env,
                    "FAKE_COMM": "python3.13",
                    "FAKE_ARGS": (
                        f"python3.13 {bad_py_flag} -m marimo run --port 12736 "
                        f"{fake_home}/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py"
                    ),
                }
                assert (
                    subprocess.run(
                        [bash_exe, "-c", harness], env=bad_py_env, check=False
                    ).returncode
                    != 0
                )

    z_cfg = tomllib.loads((REPO_ROOT / "zensical.toml").read_text(encoding="utf-8"))
    nav_targets = [next(iter(item.values())) for item in z_cfg["project"]["nav"]]
    assert "POST_RESTART_RESUME_PLAYBOOK.md" in nav_targets
    assert "POST_RESTART_RESUME_PLAYBOOK.md" in (REPO_ROOT / "docs" / "index.md").read_text(
        encoding="utf-8"
    )

    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "preflight" in just_txt and "scripts/preflight_resume.ps1" in just_txt
    assert "resume" in just_txt and "scripts/preflight_resume.sh" in just_txt
    assert "orca-doctor" in just_txt and "scripts/remote/noesis_remote_doctor.sh" in just_txt
    assert "account-status" in just_txt and "scripts/orca_account_failover.py" in just_txt
    assert "account-switch" in just_txt and "--apply" in just_txt


def test_orca_account_failover_and_ci_auth_policy() -> None:
    from scripts.orca_account_failover import evaluate_agent_failover

    # 1. Healthy active account (43% weekly, even with 80% fableWeekly) stays active cleanly
    healthy_payload = {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": "acc-1",
                "accounts": [
                    {"id": "acc-1", "email": "alpha@example.com", "organizationUuid": "org-1"},
                    {"id": "acc-2", "email": "alpha@example.com", "organizationUuid": "org-1"},
                    {"id": "acc-3", "email": "beta@example.com", "organizationUuid": "org-2"},
                ],
                "systemDefaultEmail": "sys@example.com",
            },
            "rateLimits": {
                "claude": {
                    "status": "ok",
                    "weekly": {"usedPercent": 43},
                    "fableWeekly": {"usedPercent": 80},
                    "planType": "max_20x",
                },
                "inactiveClaudeAccounts": [
                    {
                        "accountId": "acc-2",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 10}},
                    },
                    {
                        "accountId": "acc-3",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 5}},
                    },
                ],
            },
        },
    }
    res_keep = evaluate_agent_failover(healthy_payload, "claude")
    assert res_keep["needs_switch"] is False
    assert res_keep["recommended_target"] is None
    # Org duplicate acc-2 was deduplicated cleanly
    assert [c["account_id"] for c in res_keep["candidates"]] == ["acc-1", "acc-3", "system"]

    # 2. Rate-limited active account selects healthiest alternate (acc-3 at 5% over system unknown)
    limited_payload = json.loads(json.dumps(healthy_payload))
    limited_payload["result"]["rateLimits"]["claude"] = {
        "status": "error",
        "usageMetadata": {"failureKind": "rate-limited"},
    }
    res_switch = evaluate_agent_failover(limited_payload, "claude")
    assert res_switch["needs_switch"] is True
    assert res_switch["recommended_target"] == "acc-3"

    # 2b. System-default active credentials (activeAccountId == None with live rateLimits)
    sys_default_payload = {
        "ok": True,
        "result": {
            "claude": {"accounts": [], "activeAccountId": None},
            "codex": {
                "accounts": [],
                "activeAccountId": None,
                "systemDefault": {"hasAuth": True, "email": "owner@example.com"},
            },
            "rateLimits": {
                "claude": {
                    "status": "ok",
                    "weekly": {"usedPercent": 7},
                    "fableWeekly": {"usedPercent": 7},
                    "planType": "max_20x",
                    "usageMetadata": {"authProvenance": "system"},
                },
                "codex": {
                    "status": "ok",
                    "weekly": {"usedPercent": 19},
                    "planType": "promax",
                },
                "inactiveClaudeAccounts": [],
                "inactiveCodexAccounts": [],
            },
        },
    }
    res_sys_claude = evaluate_agent_failover(sys_default_payload, "claude")
    assert res_sys_claude["active_account_id"] == "system"
    assert res_sys_claude["active_label"] == "system-default"
    assert res_sys_claude["active_status"] == "ok"
    assert res_sys_claude["active_weekly_used_pct"] == 7.0
    assert res_sys_claude["active_fable_weekly_used_pct"] == 7.0
    assert res_sys_claude["needs_switch"] is False

    res_sys_codex = evaluate_agent_failover(sys_default_payload, "codex")
    assert res_sys_codex["active_account_id"] == "system"
    assert res_sys_codex["active_label"] == "ow***@example.com"
    assert res_sys_codex["active_status"] == "ok"
    assert res_sys_codex["active_weekly_used_pct"] == 19.0
    assert res_sys_codex["needs_switch"] is False
    assert [c["account_id"] for c in res_sys_codex["candidates"]] == ["system"]

    # System-default rate-limited with a healthy managed alternate triggers failover cleanly.
    sys_limited_payload = json.loads(json.dumps(sys_default_payload))
    sys_limited_payload["result"]["claude"]["accounts"] = [
        {"id": "acc-backup", "email": "backup@example.com", "organizationUuid": "org-b"}
    ]
    sys_limited_payload["result"]["rateLimits"]["claude"] = {
        "status": "error",
        "usageMetadata": {"failureKind": "rate-limited", "authProvenance": "system"},
    }
    sys_limited_payload["result"]["rateLimits"]["inactiveClaudeAccounts"] = [
        {"accountId": "acc-backup", "rateLimits": {"status": "ok", "weekly": {"usedPercent": 4}}}
    ]
    res_sys_failover = evaluate_agent_failover(sys_limited_payload, "claude")
    assert res_sys_failover["active_account_id"] == "system"
    assert res_sys_failover["needs_switch"] is True
    assert res_sys_failover["recommended_target"] == "acc-backup"

    # System-default alias (runsOnSystemDefault or matching email) is excluded from alternates.
    sys_alias_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": None,
                "systemDefault": {"hasAuth": True, "email": "owner@example.com"},
                "accounts": [
                    {
                        "id": "alias-sys",
                        "email": "owner@example.com",
                        "organizationUuid": "org-sys",
                        "runsOnSystemDefault": True,
                    },
                    {
                        "id": "alias-email-only",
                        "email": "OWNER@example.com",
                        "organizationUuid": "org-sys-2",
                    },
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "error",
                    "usageMetadata": {"failureKind": "rate-limited", "authProvenance": "system"},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "alias-sys",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 5}},
                    },
                    {
                        "accountId": "alias-email-only",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 8}},
                    },
                ],
            },
        },
    }
    res_sys_alias = evaluate_agent_failover(sys_alias_payload, "codex")
    assert res_sys_alias["active_account_id"] == "system"
    assert res_sys_alias["needs_switch"] is True
    assert res_sys_alias["recommended_target"] is None
    assert [c["account_id"] for c in res_sys_alias["candidates"]] == ["system"]

    # Unauthenticated missing-credentials (even with authProvenance=system) stays unavailable.
    missing_creds_payload = {
        "ok": True,
        "result": {
            "claude": {"accounts": [], "activeAccountId": None},
            "rateLimits": {
                "claude": {
                    "status": "error",
                    "usageMetadata": {
                        "authProvenance": "system",
                        "failureKind": "missing-credentials",
                    },
                }
            },
        },
    }
    res_missing = evaluate_agent_failover(missing_creds_payload, "claude")
    assert res_missing["active_account_id"] is None
    assert res_missing["active_status"] == "unavailable"
    assert res_missing["needs_switch"] is False

    # Provider/server error on system-default preserves system/error telemetry (PR #65 parity).
    server_err_payload = {
        "ok": True,
        "result": {
            "claude": {"accounts": [], "activeAccountId": None},
            "rateLimits": {
                "claude": {
                    "status": "error",
                    "usageMetadata": {
                        "authProvenance": "system",
                        "failureKind": "server",
                    },
                }
            },
        },
    }
    res_server_err = evaluate_agent_failover(server_err_payload, "claude")
    assert res_server_err["active_account_id"] == "system"
    assert res_server_err["active_status"] == "error"
    assert res_server_err["needs_switch"] is False

    # Distinct organizations sharing the same email remain distinct failover targets.
    shared_email_orgs_payload = {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": "acc-org1",
                "accounts": [
                    {"id": "acc-org1", "email": "shared@example.com", "organizationUuid": "org-1"},
                    {"id": "acc-org2", "email": "shared@example.com", "organizationUuid": "org-2"},
                ],
            },
            "rateLimits": {
                "claude": {
                    "status": "error",
                    "usageMetadata": {"failureKind": "rate-limited"},
                },
                "inactiveClaudeAccounts": [
                    {
                        "accountId": "acc-org2",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 9}},
                    }
                ],
            },
        },
    }
    res_shared_orgs = evaluate_agent_failover(shared_email_orgs_payload, "claude")
    assert res_shared_orgs["needs_switch"] is True
    assert res_shared_orgs["recommended_target"] == "acc-org2"

    # Claude top-level systemDefaultOrganizationUuid distinguishes same-email org B from org A.
    claude_sys_org_payload = {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": None,
                "systemDefaultEmail": "owner@example.com",
                "systemDefaultOrganizationUuid": "org-a",
                "accounts": [
                    {
                        "id": "acc-same-org-a",
                        "email": "owner@example.com",
                        "organizationUuid": "org-a",
                    },
                    {
                        "id": "acc-healthy-org-b",
                        "email": "owner@example.com",
                        "organizationUuid": "org-b",
                    },
                ],
            },
            "rateLimits": {
                "claude": {
                    "status": "error",
                    "usageMetadata": {"failureKind": "rate-limited", "authProvenance": "system"},
                },
                "inactiveClaudeAccounts": [
                    {
                        "accountId": "acc-same-org-a",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 3}},
                    },
                    {
                        "accountId": "acc-healthy-org-b",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 11}},
                    },
                ],
            },
        },
    }
    res_claude_sys_org = evaluate_agent_failover(claude_sys_org_payload, "claude")
    assert res_claude_sys_org["active_account_id"] == "system"
    assert res_claude_sys_org["needs_switch"] is True
    assert res_claude_sys_org["recommended_target"] == "acc-healthy-org-b"
    assert [c["account_id"] for c in res_claude_sys_org["candidates"]] == [
        "system",
        "acc-healthy-org-b",
    ]

    # Inactive alias sharing sys_default_email must NOT suppress healthy system alternate.
    inactive_alias_sys_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-active-other",
                "systemDefault": {"hasAuth": True, "email": "owner@example.com"},
                "accounts": [
                    {
                        "id": "acc-active-other",
                        "email": "other@example.com",
                        "organizationUuid": "org-other",
                    },
                    {
                        "id": "acc-inactive-alias",
                        "email": "owner@example.com",
                        "organizationUuid": "org-sys",
                        "runsOnSystemDefault": True,
                    },
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "error",
                    "usageMetadata": {"failureKind": "rate-limited"},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "codex-system-default",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 6}},
                    }
                ],
            },
        },
    }
    # Wave 44A: "system" is forbidden as a default failover target to protect the TradingView
    # connector, and is selectable only when callers pass allow_system_target=True explicitly.
    res_inactive_alias_sys = evaluate_agent_failover(inactive_alias_sys_payload, "codex")
    assert res_inactive_alias_sys["needs_switch"] is True
    assert res_inactive_alias_sys["recommended_target"] is None
    res_inactive_alias_sys_optin = evaluate_agent_failover(
        inactive_alias_sys_payload, "codex", allow_system_target=True
    )
    assert res_inactive_alias_sys_optin["needs_switch"] is True
    assert res_inactive_alias_sys_optin["recommended_target"] == "system"

    # Truly unauthenticated empty payload stays unavailable cleanly.
    empty_payload = {"ok": True, "result": {"claude": {"accounts": [], "activeAccountId": None}}}
    res_empty = evaluate_agent_failover(empty_payload, "claude")
    assert res_empty["active_account_id"] is None
    assert res_empty["active_status"] == "unavailable"
    assert res_empty["needs_switch"] is False

    # 3. CI workflow wires all 3 frontier families (Claude, Codex, Gemini) without GOOGLE_API_KEY
    ci_mm = (REPO_ROOT / ".github" / "workflows" / "multi-model-sota.yml").read_text(
        encoding="utf-8"
    )
    assert "GOOGLE_API_KEY" not in ci_mm
    assert "anthropic-banked-sota" in ci_mm
    assert "google-gemini" in ci_mm
    assert "OMNIROUTE_API_KEY" in ci_mm
    assert "OPENAI_API_KEY" in ci_mm
    assert "GEMINI_API_KEY" in ci_mm


def test_compounding_reflection_script_cli_and_docs(tmp_path: Path) -> None:
    import sys

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "reflect *args:" in just_text
    assert "scripts/run_compounding_reflection.py" in just_text
    assert (REPO_ROOT / "docs" / "COMPOUNDING_SELF_REFLECTION_LOOP.md").is_file()

    arch = json.loads((REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8"))
    entrypoints = arch.get("entrypoints", {})
    assert entrypoints.get("compounding_reflection") == "scripts/run_compounding_reflection.py"
    assert entrypoints.get("dspy_self_reflect") == "evals/dspy_self_reflect.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_compounding_reflection.py"),
            "--offline",
            "--manifest-dir",
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Reflection CLI failed:\n{proc.stderr}\n{proc.stdout}"
    assert (tmp_path / "compounding_self_reflection_manifest.json").is_file()


def test_fnox_age_secret_profiles_and_wsl_bootstrap_convergence() -> None:
    fnox_path = REPO_ROOT / "fnox.toml"
    assert fnox_path.is_file(), "Missing fnox.toml"
    fnox_raw = fnox_path.read_text(encoding="utf-8")
    assert "AGE-SECRET-KEY-" not in fnox_raw, "Private age secret key must never be in fnox.toml"
    assert not re.search(r"\b(?:PK|AK)[0-9A-Z]{16,28}\b", fnox_raw), (
        "Plaintext Alpaca API key must never be in fnox.toml"
    )
    fnox_doc = tomllib.loads(fnox_raw)
    assert fnox_doc.get("default_provider") == "age"
    assert fnox_doc["providers"]["age"]["type"] == "age"
    assert "paper" in fnox_doc.get("profiles", {})
    assert fnox_doc["profiles"]["paper"]["secrets"]["ALPACA_PAPER"]["default"] == "true"
    assert fnox_doc["profiles"]["paper"]["secrets"]["IBKR_PORT"]["default"] == "4002"
    live_prof = fnox_doc["profiles"]["live"]
    assert live_prof["providers"]["age_live"]["type"] == "age"
    assert live_prof["providers"]["age_live"]["key_file"] == "~/.config/fnox/live-age.txt"
    assert live_prof["secrets"]["LIVE_EXECUTION_ENABLED"]["default"] == "false"

    mise_doc = tomllib.loads((REPO_ROOT / "mise.toml").read_text(encoding="utf-8"))
    assert "fnox" in mise_doc["tools"] and "age" in mise_doc["tools"]

    wsl_sh_path = REPO_ROOT / "scripts" / "grand_reset" / "01_wsl_bootstrap.sh"
    wsl_sh_bytes = wsl_sh_path.read_bytes()
    assert b"\r\n" not in wsl_sh_bytes, "01_wsl_bootstrap.sh must use LF line endings"
    wsl_sh = wsl_sh_bytes.decode("utf-8")
    assert 'cat >"$LANE_ENV"' not in wsl_sh and "create_placeholder_env" not in wsl_sh
    assert "FNOX_AGE_KEY_FILE" in wsl_sh and ".config/fnox" in wsl_sh
    assert ".gemini/config/skills.json" in wsl_sh
    assert ".pi/agent/mcp.json" in wsl_sh and ".pi/mcp.json" in wsl_sh
    for token in (
        "$HOME/orca/workspaces",
        "safe.directory",
        "environment.d",
        "99-tier0-sota-runtime.conf",
        "TRIVY_CACHE_DIR=${HOME}/.cache/trivy",
        "opencode.json",
        "$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.local/npm-global/bin",
    ):
        assert token in wsl_sh, f"01_wsl_bootstrap.sh missing convergence token {token!r}"
    assert "TRIVY_CACHE_DIR=/mnt/z/sota-cache/trivy" not in wsl_sh
    if os.name != "nt":
        bash_exe = shutil.which("bash")
        if bash_exe is not None:
            chk = subprocess.run(
                [bash_exe, "-n", str(wsl_sh_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk.returncode == 0, f"01_wsl_bootstrap.sh bash -n failed: {chk.stderr}"
        sc_exe = shutil.which("shellcheck")
        if sc_exe is not None:
            sc = subprocess.run(
                [sc_exe, str(wsl_sh_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert sc.returncode == 0, f"01_wsl_bootstrap.sh shellcheck failed:\n{sc.stdout}"

    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    for token in (
        "fnox-check:",
        "scan",
        "paper-farm",
        "tv-confirm-paper",
        "open-agy-wsl:",
        "agent-scan:",
        "SNYK_CFG_TELEMETRY",
        "SNYK_DISABLE_ANALYTICS",
        "SNYK_TOKEN",
    ):
        assert token in just_txt, f"justfile missing {token!r}"


def _just_recipe_bodies(just_txt: str, name: str) -> dict[str, str]:
    """Return the ``[unix]`` / ``[windows]`` bodies of one justfile recipe, keyed by OS."""
    lines = just_txt.splitlines()
    bodies: dict[str, str] = {}
    for idx, line in enumerate(lines[:-1]):
        attr = re.fullmatch(r"\[(unix|windows)\]", line)
        if attr and re.fullmatch(rf"{re.escape(name)}(?: [^:]*)?:", lines[idx + 1]):
            body: list[str] = []
            for nxt in lines[idx + 2 :]:
                if nxt and not nxt.startswith("    "):
                    break
                body.append(nxt)
            bodies[attr.group(1)] = "\n".join(body)
    return bodies


def test_isolated_cli_recipes_pin_versions_and_guards() -> None:
    """On-demand isolated CLIs (uvx / uv --with / npx) run exact pinned versions behind guards."""
    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    specs = ISOLATED_CLI_SPEC_RE.findall(just_txt)
    for spec in specs:
        assert EXACT_PYPI_PIN_RE.fullmatch(spec), f"isolated CLI {spec!r} lacks an exact == pin"
    pinned = {spec.split("==", 1)[0] for spec in specs}
    assert {"crosshair-tool", "mutmut", "allure-pytest", "snyk-agent-scan"} <= pinned
    npx_specs = re.findall(r"\bnpx --yes (\S+)", just_txt)
    assert npx_specs, "expected the pinned npx Allure report CLI"
    for spec in npx_specs:
        assert re.fullmatch(r"[A-Za-z0-9@/._-]+@\d+(?:\.\d+)+", spec), f"npx {spec!r} unpinned"

    crosshair = _just_recipe_bodies(just_txt, "crosshair")
    assert set(crosshair) == {"unix", "windows"}
    crosshair_pins = {
        pin for text in crosshair.values() for pin in re.findall(r"crosshair-tool==\S+", text)
    }
    assert len(crosshair_pins) == 1, f"crosshair pins differ across platforms: {crosshair_pins}"

    mutate = _just_recipe_bodies(just_txt, "mutate-risk")
    assert set(mutate) == {"unix"}
    mutate_body = mutate["unix"]
    assert 'tmp_work="$(mktemp -d)"' in mutate_body
    assert mutate_body.index('cd "$tmp_work"') < mutate_body.index("--with mutmut==")
    assert len(set(re.findall(r"mutmut==\S+", mutate_body))) == 1

    starred = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    frontier = {
        str(cand["slug"]): cand
        for layer_doc in starred["earned_trigger_frontier_l11_to_l15"].values()
        for cand in layer_doc.get("candidates", [])
    }
    scan_pin = frontier["snyk/agent-scan"]["pypi"]
    assert EXACT_PYPI_PIN_RE.fullmatch(scan_pin)
    agent_scan = _just_recipe_bodies(just_txt, "agent-scan")
    assert set(agent_scan) == {"unix", "windows"}
    # The credentials the scanner must never see are cleared by real statements, not just named.
    unix_unset = re.findall(r"(?m)^\s*unset ([^\n]+)$", agent_scan["unix"])
    win_cleared = re.findall(
        r"foreach \(\$v in @\(([^)]*)\)\) \{ Remove-Item \"Env:\$v\"", agent_scan["windows"]
    )
    cleared = {
        "unix": set(" ".join(unix_unset).split()),
        "windows": set(re.findall(r"'([A-Z0-9_]+)'", " ".join(win_cleared))),
    }
    clear_marker = {"unix": "unset ", "windows": "Remove-Item"}
    must_clear = {
        "SNYK_TOKEN",
        "APCA_API_KEY_ID",
        "APCA_API_SECRET_KEY",
        "ALPACA_LIVE_API_KEY",
        "ALPACA_LIVE_SECRET_KEY",
    }
    for os_name, text in agent_scan.items():
        assert text.count(f"--from {scan_pin} ") == 2, os_name
        missing = must_clear - cleared[os_name]
        assert not missing, f"{os_name} agent-scan must clear {sorted(missing)} before scanning"
        assert text.index(clear_marker[os_name]) < text.index(f"--from {scan_pin} ")

    tv_ps1 = (REPO_ROOT / "scripts" / "tv_console.ps1").read_text(encoding="utf-8")
    hints = re.findall(r"uvx --from (\S+)", tv_ps1)
    pine_pin = frontier["paulieb89/pinescript-mcp"]["pypi"]
    assert hints == [pine_pin]
    assert all(EXACT_PYPI_PIN_RE.fullmatch(hint) for hint in hints)

    tickets_py = (REPO_ROOT / "src" / "tier0_sota" / "tv" / "tickets.py").read_text(
        encoding="utf-8"
    )
    ticket_pine_hints = re.findall(r"uvx --from (\S+)", tickets_py)
    assert ticket_pine_hints and all(hint == pine_pin for hint in ticket_pine_hints), (
        f"Unpinned pinescript-mcp uvx invocation in tickets.py: {ticket_pine_hints}"
    )

    crosshair_py = (REPO_ROOT / "evals" / "symbolic_risk_crosshair.py").read_text(encoding="utf-8")
    crosshair_hints = re.findall(r"uvx --from (\S+)", crosshair_py)
    crosshair_pin = next(iter(crosshair_pins))
    assert crosshair_hints == [crosshair_pin], (
        f"Unpinned crosshair-tool uvx invocation in symbolic_risk_crosshair.py: {crosshair_hints}"
    )


def test_fnox_live_profile_physical_key_isolation_and_tv_confirm_paper_recipe() -> None:
    """Enforce live key isolation (own age identity, no tracked ciphertext) and tv-confirm-paper."""
    fnox_raw = (REPO_ROOT / "fnox.toml").read_text(encoding="utf-8")
    assert "AGE-SECRET-KEY-" not in fnox_raw
    assert not re.search(r"\b(?:PK|AK)[0-9A-Z]{16,28}\b", fnox_raw)
    assert "api.alpaca.markets" not in fnox_raw.lower()

    fnox_doc = tomllib.loads(fnox_raw)
    default_age = fnox_doc["providers"]["age"]
    assert default_age["type"] == "age"
    assert default_age.get("key_file") != "~/.config/fnox/live-age.txt"

    live_prof = fnox_doc["profiles"]["live"]
    age_live = live_prof["providers"]["age_live"]
    assert age_live["type"] == "age"
    live_key_file = age_live["key_file"]
    assert live_key_file == "~/.config/fnox/live-age.txt"
    assert live_key_file != "~/.config/fnox/age.txt"
    assert live_key_file != default_age.get("key_file")
    # The live identity must be a different keypair, so the default key cannot decrypt live values.
    assert age_live["recipients"], "age_live needs its own recipient"
    assert not set(age_live["recipients"]) & set(default_age["recipients"])

    live_secrets = live_prof["secrets"]
    assert live_secrets["LIVE_EXECUTION_ENABLED"]["default"] == "false"
    # Live key ciphertext lives in the user-level fnox config. A project-level declaration would
    # shadow that value, and a tracked value would put ciphertext into git history.
    for live_key_name in ("ALPACA_LIVE_API_KEY", "ALPACA_LIVE_SECRET_KEY"):
        assert live_key_name not in live_secrets, (
            f"{live_key_name} must not be declared in the tracked fnox.toml"
        )
        assert live_key_name not in fnox_doc.get("secrets", {})
        assert live_key_name not in fnox_doc["profiles"]["paper"].get("secrets", {})

    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    blocks = re.findall(
        r"(?ms)^\[(unix|windows)\]\ntv-confirm-paper alert_id \*args:\n((?:    [^\n]*\n?)+)",
        just_txt,
    )
    by_os = dict(blocks)
    assert set(by_os.keys()) == {"unix", "windows"}, (
        f"justfile must define [unix] and [windows] tv-confirm-paper recipes; got {sorted(by_os)}"
    )
    for os_name, body in by_os.items():
        assert "fnox exec --profile paper --" in body, f"{os_name} recipe must use --profile paper"
        assert "tier0_sota.live.runner" in body
        assert "--confirm-tv-alert" in body
        for forbidden in ("--profile live", "api.alpaca.markets", "live-age.txt", "9223"):
            assert forbidden not in body, f"Forbidden {forbidden!r} in {os_name} tv-confirm-paper"
    for live_port in ("4001", "7496", "8798", "8796"):
        assert live_port in by_os["unix"], f"Unix tv-confirm-paper must guard live port {live_port}"
    assert "ALPACA_LIVE_API_KEY" in just_txt and "ALPACA_LIVE_SECRET_KEY" in just_txt


def test_caddyfile_loopback_binding_and_duckdb_csrf_posture() -> None:
    """Pin loopback-only Caddy binding and anchored DuckDB Origin CSRF guard under host net."""
    compose_raw = (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_raw)
    ts = compose["services"]["tearsheets"]
    assert re.fullmatch(
        r"caddy:\d+\.\d+\.\d+-alpine(?:@sha256:[0-9a-f]{64})?",
        ts["image"],
    ), ts["image"]
    assert ts.get("network_mode") == "host"
    assert "./Caddyfile:/etc/caddy/Caddyfile:ro" in ts.get("volumes", [])
    assert ts.get("command") == [
        "caddy",
        "run",
        "--config",
        "/etc/caddy/Caddyfile",
        "--adapter",
        "caddyfile",
    ]

    caddy_path = REPO_ROOT / "docker" / "Caddyfile"
    assert caddy_path.is_file(), "docker/Caddyfile must exist"
    raw = caddy_path.read_text(encoding="utf-8")
    active_lines = [
        line.strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    active_text = "\n".join(active_lines)

    assert not re.search(r"\b0\.0\.0\.0\b", active_text), (
        "Caddyfile must never bind wildcard all-interfaces IPv4"
    )
    assert "bind ::" not in active_text, "Caddyfile must never bind wildcard ::"
    for bad_port in (*LIVE_PORTS, "9223"):
        assert f":{bad_port}" not in active_text, f"Caddyfile must never reference port {bad_port}"

    # Parse top-level blocks (global options + site blocks) by brace depth.
    blocks: list[tuple[str, str]] = []
    header = ""
    buf: list[str] = []
    depth = 0
    for line in active_lines:
        if depth == 0:
            if line.endswith("{"):
                header = line[:-1].strip()
                buf = []
                depth = 1
            continue
        depth += line.count("{") - line.count("}")
        if depth == 0:
            blocks.append((header, "\n".join(buf)))
            header = ""
            buf = []
        else:
            buf.append(line)

    assert depth == 0, "Unbalanced braces in docker/Caddyfile"
    global_blocks = [body for hdr, body in blocks if hdr == ""]
    site_blocks = [(hdr, body) for hdr, body in blocks if hdr != ""]
    assert global_blocks and "admin off" in global_blocks[0], "Caddy admin API must be disabled"
    assert len(site_blocks) >= 2, f"Expected :18793 and :4213 site blocks, got {len(site_blocks)}"

    by_port: dict[str, str] = {}
    for hdr, body in site_blocks:
        assert re.search(r"(?m)^bind 127\.0\.0\.1$", body), (
            f"Site block {hdr!r} under network_mode=host must explicitly declare `bind 127.0.0.1`"
        )
        assert not re.search(r"(?m)^bind\s+(?!127\.0\.0\.1$)", body), (
            f"Site block {hdr!r} has non-loopback bind directive"
        )
        if ":18793" in hdr:
            by_port["18793"] = body
        if ":4213" in hdr:
            by_port["4213"] = body

    assert set(by_port.keys()) == {"18793", "4213"}, f"Missing required ports: {sorted(by_port)}"
    assert "file_server browse" in by_port["18793"]
    assert "/sota-data/manifests" in by_port["18793"]

    duck_body = by_port["4213"]
    expected_origin_rx = r"^http://(127\.0\.0\.1|localhost):4213$"
    assert f"@loopback_origin header_regexp Origin {expected_origin_rx}" in duck_body
    assert "handle @loopback_origin {" in duck_body
    assert "reverse_proxy 127.0.0.1:4214 {" in duck_body
    assert "header_up Origin http://localhost:4214" in duck_body
    assert duck_body.count("flush_interval -1") == 2, (
        "Both DuckDB :4214 reverse_proxy blocks must set `flush_interval -1` for SSE /localEvents"
    )

    # Fallback `handle` must NOT rewrite Origin so foreign/missing Origins still hit DuckDB 401.
    fallback_match = re.search(r"(?ms)^handle \{(.*?)\n\}$", duck_body)
    assert fallback_match is not None, "Missing fallback handle block for non-loopback Origins"
    fallback_body = fallback_match.group(1)
    assert "reverse_proxy 127.0.0.1:4214" in fallback_body
    assert "flush_interval -1" in fallback_body
    assert "header_up Origin" not in fallback_body

    compiled = re.compile(expected_origin_rx)
    for allowed in ("http://127.0.0.1:4213", "http://localhost:4213"):
        assert compiled.match(allowed), f"Expected loopback origin allowed: {allowed}"
    for blocked in (
        "https://evil.example",
        "http://127.0.0.1:4213.evil.example",
        "http://localhost:42130",
        "http://127.0.0.1:4213/extra",
        "https://127.0.0.1:4213",
        "null",
        "",
    ):
        assert not compiled.match(blocked), f"Expected origin rejected: {blocked}"


def _load_script_module(module_name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_orca_account_failover_wsl2_safety_and_error_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failover = _load_script_module("orca_account_failover_test", "scripts/orca_account_failover.py")

    # Never invoke subprocess when executable is refused or missing.
    spawned: list[list[str]] = []

    def _forbid_run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        spawned.append(cmd)
        raise AssertionError(f"subprocess.run must not be called for refused executable: {cmd}")

    monkeypatch.setattr(failover.subprocess, "run", _forbid_run)

    if os.name != "nt":
        assert failover._is_forbidden_gnome_orca("/usr/bin/orca") is True
        symlink_path = tmp_path / "orca-ide"
        symlink_path.symlink_to("/usr/bin/orca")
        assert failover._is_forbidden_gnome_orca(str(symlink_path)) is True

        monkeypatch.setenv("ORCA_CLI_COMMAND", str(symlink_path))
        with pytest.raises(FileNotFoundError, match="GNOME screen reader"):
            failover._run_orca_json(["account", "list"])
        assert spawned == []

        # Default POSIX lookup must look for `orca-ide` (never bare `orca`).
        monkeypatch.delenv("ORCA_CLI_COMMAND", raising=False)
        looked_up: list[str] = []

        def _fake_which(name: str) -> str | None:
            looked_up.append(name)
            return None

        with monkeypatch.context() as mp:
            mp.setattr(failover.shutil, "which", _fake_which)
            with pytest.raises(FileNotFoundError, match="orca-ide"):
                failover._resolve_orca_executable()
            assert looked_up == ["orca-ide"]

            # Even if `shutil.which("orca-ide")` resolves to `/usr/bin/orca`, refuse before spawn.
            mp.setattr(failover.shutil, "which", lambda _name: "/usr/bin/orca")
            with pytest.raises(FileNotFoundError, match="GNOME screen reader"):
                failover._run_orca_json(["account", "list"])
            assert spawned == []

    # ORCA_CLI_COMMAND pointing to a safe executable resolves cleanly.
    fake_cli = tmp_path / "fake-orca-ide"
    fake_cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("ORCA_CLI_COMMAND", str(fake_cli))
    assert failover._resolve_orca_executable() == str(fake_cli)

    # Error redaction strips Bearer, sk- keys, JWTs, quoted JSON creds, token=..., and emails.
    # Assemble synthetic tokens dynamically so static scanners (gitleaks) never flag fixtures.
    fake_api_key = "-".join(["sk", "synthetic", "ABCDEF1234567890"])
    fake_jwt = ".".join(["eyJ" + "A" * 12, "eyJ" + "B" * 12, "sig_" + "C" * 12])
    quoted_tok = "_".join(["tok", "quoted", "xyz12345"])
    quoted_api = "_".join(["quoted", "api", "val", "999"])
    raw_err = (
        f"auth failed for alice.smith@example.com with Bearer secret_tok_123 "
        f"{fake_api_key} {fake_jwt} access_token=topsecret_value "
        f'{{"access_token": "{quoted_tok}", "api_key": "{quoted_api}"}}'
    )
    redacted = failover._redact_sensitive_text(raw_err)
    assert "alice.smith@example.com" not in redacted
    assert "al***@example.com" in redacted
    assert "secret_tok_123" not in redacted
    assert fake_api_key not in redacted
    assert fake_jwt not in redacted
    assert "topsecret_value" not in redacted
    assert quoted_tok not in redacted
    assert quoted_api not in redacted
    assert "[REDACTED]" in redacted

    def _failing_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr="token=my_secret_xyz for bob.jones@example.com",
        )

    monkeypatch.setattr(failover.subprocess, "run", _failing_run)
    with pytest.raises(RuntimeError) as exc_info:
        failover._run_orca_json(["account", "list"])
    err_msg = str(exc_info.value)
    assert err_msg == "orca_cli_failed exit_code=1"
    assert "my_secret_xyz" not in err_msg
    assert "bob.jones@example.com" not in err_msg
    assert "bo***@example.com" not in err_msg

    # Structured JSON error responses must emit only safe machine codes + exit_code (no message).
    json_not_ok = json.dumps(
        {
            "ok": False,
            "error": "rate_limited",
            "code": 429,
            "message": f'failed for carol.test@example.com {{"refresh_token": "{quoted_tok}"}}',
            "access_token": quoted_tok,
            "raw_payload_dump": "SENSITIVE_EXTRA_BLOB_42",
        }
    )

    def _json_not_ok_run(
        cmd: list[str], *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json_not_ok, stderr="")

    monkeypatch.setattr(failover.subprocess, "run", _json_not_ok_run)
    with pytest.raises(RuntimeError) as json_exc:
        failover._run_orca_json(["account", "list"])
    json_err_msg = str(json_exc.value)
    assert "exit_code=0" in json_err_msg
    assert "error=rate_limited" in json_err_msg
    assert "code=429" in json_err_msg
    assert "ca***@example.com" not in json_err_msg
    assert "carol.test@example.com" not in json_err_msg
    assert quoted_tok not in json_err_msg
    assert "SENSITIVE_EXTRA_BLOB_42" not in json_err_msg
    assert '"access_token"' not in json_err_msg


def test_multi_runtime_configs_and_5x5_mcp_parity(tmp_path: Path) -> None:
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text("utf-8"))
    assert "hooks" not in codex_cfg
    assert codex_cfg.get("sandbox_mode") == "workspace-write"
    assert codex_cfg.get("service_tier") == "default"
    features = codex_cfg.get("features", {})
    assert features.get("fast_mode") is False
    assert features.get("ultrafast_mode") is False
    assert features.get("multi_agent_v2") is True
    assert features.get("memories") is True
    assert features.get("goals") is True
    assert "multi_agent" not in features
    assert "hooks" not in features

    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text("utf-8"))
    deny_rules = claude_cfg.get("permissions", {}).get("deny", [])
    ask_rules = claude_cfg.get("permissions", {}).get("ask", [])
    for required_deny in (
        "Edit(src/tier0_sota/risk.py)",
        "Write(src/tier0_sota/risk.py)",
        "mcp__alpaca-live__place_*",
        "mcp__alpaca-live__replace_*",
        "mcp__alpaca-live__cancel_*",
        "mcp__alpaca-live__close_*",
        "mcp__alpaca-live__exercise_*",
        "mcp__alpaca-live__do_not_exercise_*",
        "mcp__alpaca-live__update_*",
        "Bash(*python*.claude/skills/*)",
        "Bash(*.claude/skills/*.py*)",
        "Bash(*skills/*/scripts/*)",
        "Bash(*uv run*.claude/skills/*)",
        "PowerShell(*python*.claude/skills/*)",
        "PowerShell(*.claude/skills/*.py*)",
    ):
        assert required_deny in deny_rules
        assert required_deny not in ask_rules
    assert "Edit(/src/tier0_sota/risk.py)" not in deny_rules
    assert "Edit(/src/tier0_sota/risk.py)" not in ask_rules

    mise_cfg = tomllib.loads((REPO_ROOT / "mise.toml").read_text("utf-8"))
    assert mise_cfg["tools"]["node"] == "24"

    # Verify scripts/preflight_resume.sh has unique # 1..# 14 gate headers (incl. Gate #14 Orca).
    preflight_text = (REPO_ROOT / "scripts" / "preflight_resume.sh").read_text("utf-8")
    gate_nums = [int(m) for m in re.findall(r"(?m)^# (\d+)\.\s+", preflight_text)]
    assert gate_nums == list(range(1, 15)), f"Unexpected preflight gate numbering: {gate_nums}"

    sync_mod = _load_script_module("sync_manifest_test", "scripts/sync_manifest.py")
    root_mcp = json.loads((REPO_ROOT / ".mcp.json").read_text("utf-8"))
    gemini_cfg = json.loads((REPO_ROOT / ".gemini" / "settings.json").read_text("utf-8"))
    opencode_cfg = json.loads((REPO_ROOT / "opencode.json").read_text("utf-8"))
    pi_cfg = json.loads((REPO_ROOT / ".pi" / "mcp.json").read_text("utf-8"))
    assert not (REPO_ROOT / ".omp" / "mcp.json").exists()

    parity = sync_mod._verify_mcp_config_parity(
        root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
    )
    assert len(parity) == 6
    assert ".pi/mcp.json" in parity
    assert ".omp/mcp.json" not in parity

    # Mutating args or env in any runtime config must fail parity verification.
    drifted_codex = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text("utf-8"))
    drifted_codex["mcp_servers"]["xerj"]["args"] = ["--drifted"]
    with pytest.raises(ValueError, match=r"\.codex/config\.toml"):
        sync_mod._verify_mcp_config_parity(
            root_mcp, claude_cfg, drifted_codex, gemini_cfg, opencode_cfg, pi_cfg
        )

    drifted_pi = json.loads((REPO_ROOT / ".pi" / "mcp.json").read_text("utf-8"))
    drifted_pi["mcpServers"]["xerj"]["args"] = ["--drifted-pi"]
    with pytest.raises(ValueError, match=r"\.pi/mcp\.json"):
        sync_mod._verify_mcp_config_parity(
            root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, drifted_pi
        )

    drifted_opencode = json.loads((REPO_ROOT / "opencode.json").read_text("utf-8"))
    env_sentinel = "_".join(["SUPER", "SECRET", "ENV", "VAL", "98765"])
    drifted_opencode["mcp"]["servers"]["edgartools"]["environment"] = {"DRIFT_KEY": env_sentinel}
    with pytest.raises(ValueError, match=r"opencode\.json") as env_exc:
        sync_mod._verify_mcp_config_parity(
            root_mcp, claude_cfg, codex_cfg, gemini_cfg, drifted_opencode, pi_cfg
        )
    env_err = str(env_exc.value)
    assert "edgartools" in env_err
    assert "DRIFT_KEY" in env_err
    assert env_sentinel not in env_err

    # Disabled server (`disabled: True`) and non-stdio/non-local transport must fail closed.
    disabled_oc = json.loads((REPO_ROOT / "opencode.json").read_text("utf-8"))
    disabled_oc["mcp"]["servers"]["xerj"]["disabled"] = True
    with pytest.raises(ValueError, match="disabled"):
        sync_mod._verify_mcp_config_parity(
            root_mcp, claude_cfg, codex_cfg, gemini_cfg, disabled_oc, pi_cfg
        )

    http_claude = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text("utf-8"))
    http_claude["mcpServers"]["xerj"]["type"] = "http"
    with pytest.raises(ValueError, match="stdio/local transport"):
        sync_mod._verify_mcp_config_parity(
            root_mcp, http_claude, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
        )

    # _check_zero_hooks allows omitted `[features].hooks` (and explicit false),
    # guards non-dict `features`, and rejects truthy hooks, [hooks], plugins, or `.omp/hooks*`.
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    (codex_dir / "config.toml").write_text("[features]\nfast_mode = true\n", encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is True
    (codex_dir / "config.toml").write_text("[features]\nhooks = false\n", encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is True
    (codex_dir / "config.toml").write_text('features = "not-a-table"\n', encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is True
    (codex_dir / "config.toml").write_text("[features]\nhooks = true\n", encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is False
    (codex_dir / "config.toml").write_text('[hooks]\nrun = "x"\n', encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is False
    (codex_dir / "config.toml").write_text("[features]\nfast_mode = true\n", encoding="utf-8")
    (tmp_path / "opencode.json").write_text('{"plugins": ["bad-plugin"]}\n', encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is False
    (tmp_path / "opencode.json").write_text('{"plugins": []}\n', encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is True
    omp_dir = tmp_path / ".omp"
    omp_dir.mkdir(parents=True, exist_ok=True)
    (omp_dir / "hooks.json").write_text("{}", encoding="utf-8")
    assert sync_mod._check_zero_hooks(tmp_path) is False

    llm_doc = sync_mod.build_llm_harness_manifest(REPO_ROOT)
    assert llm_doc["live_hosted_portals_count"] == 15
    assert llm_doc["extended_portals_count"] == 3
    assert llm_doc["total_live_portals_count"] == 18
    assert llm_doc["mcp_servers"]["parity_count"] == "6/6"
    assert llm_doc["mcp_servers"]["transport"] == "stdio"
    assert llm_doc["mcp_servers"]["parity_fields_verified"] == ["command", "args", "env"]
    cmds = set(llm_doc["upstream_verification_commands"].values())
    for expected_cmd in (
        "just adr-check",
        "just security",
        "just fnox-check",
        "just orca-doctor",
        "just crosshair",
        "just test-report",
        "just mutate-risk",
        "just reflect",
    ):
        assert expected_cmd in cmds, f"Missing recipe in LLM_HARNESS_MANIFEST: {expected_cmd}"


def test_agy_mcp_payload_matches_repo_servers() -> None:
    """The AGY mcp_config.json that 02_runtimes writes declares the repository's MCP servers: the
    same direct binaries and env, and the repository venv's entry points for the two uv servers."""
    ps1 = (REPO_ROOT / "scripts" / "grand_reset" / "02_runtimes_agy_orca_setup.ps1").read_text(
        encoding="utf-8"
    )
    repo = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]

    def hashtable(name: str) -> str:
        match = re.search(rf"(?ms)^\${name} = \[ordered\]@\{{\n(.*?)\n\}}$", ps1)
        assert match is not None, name
        return match.group(1)

    def server_spec(body: str) -> dict[str, Any]:
        command = re.search(r'(?m)^\s*command\s*=\s*"([^"]*)"$', body)
        args = re.search(r"(?m)^\s*args\s*=\s*@\(([^)]*)\)$", body)
        env = re.search(r"(?ms)^\s*env\s*=\s*\[ordered\]@\{\n(.*?)\n\s*\}$", body)
        assert command is not None and args is not None, body
        return {
            "command": command.group(1),
            "args": re.findall(r'"([^"]*)"', args.group(1)),
            "env": dict(re.findall(r'(?m)^\s*(\w+)\s*=\s*"([^"]*)"$', env.group(1))) if env else {},
        }

    servers_text = hashtable("CleanMcpServers")
    edgar_text = hashtable("EdgarServerSpec")
    servers: dict[str, dict[str, Any]] = {}
    for name, body, ref in re.findall(
        r'(?ms)^    "([a-z-]+)" = (?:\[ordered\]@\{\n(.*?)\n    \}|\$(\w+))$', servers_text
    ):
        servers[name] = server_spec(edgar_text if ref == "EdgarServerSpec" else body)
    expected = re.search(r"(?m)^\$ExpectedMcps = @\(([^)]*)\)$", ps1)
    assert expected is not None
    assert set(re.findall(r'"([^"]+)"', expected.group(1))) == set(servers) == set(repo)

    for name in ("codebase-memory", "xerj"):
        assert servers[name] == {
            "command": repo[name]["command"],
            "args": repo[name]["args"],
            "env": repo[name].get("env", {}),
        }, name
    root = "$RepoRootSlash"
    assert "$RepoRootSlash = ($RepoRoot.Replace('\\', '/').TrimEnd('/'))" in ps1
    nautilus = repo["nautilus-engine"]
    assert nautilus["command"] == "uv" and nautilus["args"][:3] == ["run", "--no-sync", "python"]
    assert servers["nautilus-engine"]["command"] == f"{root}/.venv/Scripts/python.exe"
    assert servers["nautilus-engine"]["args"] == [f"{root}/{nautilus['args'][3]}"]
    assert servers["nautilus-engine"]["env"]["PYTHONPATH"] == f"{root}/src;{root}"
    edgar = repo["edgartools"]
    assert edgar["command"] == "uv" and edgar["args"][:2] == ["run", "--no-sync"]
    assert servers["edgartools"] == {
        "command": f"{root}/.venv/Scripts/{edgar['args'][2]}.exe",
        "args": [],
        "env": {},
    }
    # EDGAR_IDENTITY is read from the user's environment at reset time, never written here.
    assert '$EdgarIdentityVal = Get-PersistedEnvVar -Name "EDGAR_IDENTITY"' in ps1
    assert re.search(r"(?m)^\s*EDGAR_IDENTITY = \$EdgarIdentityVal$", ps1)
    payload = servers_text + edgar_text
    assert "bash" not in payload and not re.search(r"\b[A-Za-z]:[\\/]", payload)
    assert "$AgyMcpPayload = [ordered]@{ mcpServers = $CleanMcpServers }" in ps1
    assert '$AgyMcpTarget = Join-Path $AgyConfigDir "mcp_config.json"' in ps1
    # the payload is written to that target via fail-closed ConvertTo-JsonStrict + write-if-changed
    assert (
        "$AgyMcpContent = ConvertTo-JsonStrict -InputObject $AgyMcpPayload "
        "-TargetPath $AgyMcpTarget" in ps1
    )
    assert re.search(
        r"(?m)^(?:\[void\]\()?Write-Utf8NoBomIfChanged -Path \$AgyMcpTarget "
        r"-Content \$AgyMcpContent\)?$",
        ps1,
    )


def test_edgartools_mcp_entry_point_resolves() -> None:
    """The edgartools MCP command the runtimes start is a console script of the locked L1 winner
    edgartools, and it loads."""
    from importlib.metadata import entry_points

    server = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"][
        "edgartools"
    ]
    assert server["command"] == "uv" and server["args"][:2] == ["run", "--no-sync"]
    (script,) = server["args"][2:]
    matches = list(entry_points(group="console_scripts", name=script))
    assert len(matches) == 1, (script, matches)
    (entry,) = matches
    assert entry.dist is not None
    dist = re.sub(r"[-_.]+", "-", entry.dist.name).lower()
    upstream = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    assert dist == "edgartools" and dist in upstream["layers"]["L1"]["winners"]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert entry.dist.version == {pkg["name"]: pkg["version"] for pkg in lock["package"]}[dist]
    assert callable(entry.load())


def test_grand_reset_writes_agy_skills_json_with_repo_path() -> None:
    """00 (with -Execute -CleanAgyReinstall) and 02 each write a user-level AGY skills.json on
    Windows and 01 writes one in WSL; each holds one entry, the repository's .claude/skills, scoped
    to the same seven locked Governance Spine skills."""
    reset_dir = REPO_ROOT / "scripts" / "grand_reset"
    repo_root_param = "[string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),"
    spines: dict[str, list[str]] = {}
    for script, spine_var, target in (
        (
            "00_clean_disk_z_and_agy_reset.ps1",
            "globalGovernanceSpineSkills",
            '$AgySkillsConfigTarget = Join-Path $AgyDir "config\\skills.json"',
        ),
        (
            "02_runtimes_agy_orca_setup.ps1",
            "GlobalGovernanceSpineSkills",
            '$AgySkillsConfigTarget = Join-Path $AgyConfigDir "skills.json"',
        ),
    ):
        text = (reset_dir / script).read_text(encoding="utf-8")
        assert repo_root_param in text, script
        assert '$SkillsSourceDir = Join-Path $RepoRoot ".claude\\skills"' in text
        assert "$SkillsSourceSlash = ($SkillsSourceDir.Replace('\\', '/').TrimEnd('/'))" in text
        assert target in text, script
        # user-level: the target sits under the Windows user's profile; each link is set once
        chain = ["[string]$HomeDir = $env:USERPROFILE,", '$AgyDir = Join-Path $HomeDir ".gemini"']
        if script.startswith("02_"):
            chain.append('$AgyConfigDir = Join-Path $AgyDir "config"')
        for link in chain:
            assert link in text, (script, link)
        for var in ("HomeDir", "AgyDir", "AgyConfigDir", "AgySkillsConfigTarget"):
            assert len(re.findall(rf"(?m)^\s*(?:\[string\])?\${var}\s*=", text)) <= 1, (script, var)
        array = re.search(rf"(?ms)^\s*\${spine_var} = @\((.*?)\)$", text)
        assert array is not None, script
        spines[script] = re.findall(r'"([^"]+)"', array.group(1))
        payload = re.search(
            # exactly one entry: the entries list closes right after the first entry
            r"(?ms)^\s*\$agySkillsPayload = \[ordered\]@\{\s*entries = @\(\s*"
            r"\[ordered\]@\{([^{}]*)\}\s*\)",
            text,
            re.IGNORECASE,
        )
        assert payload is not None, script
        fields = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(\S+)\s*$", payload.group(1)))
        assert fields == {"path": "$SkillsSourceSlash", "include_only": f"${spine_var}"}, script
        if script.startswith("02_"):
            assert (
                "$AgySkillsContent = ConvertTo-JsonStrict -InputObject $AgySkillsPayload "
                "-TargetPath $AgySkillsConfigTarget" in text
            )
            assert re.search(
                r"(?m)^(?:\[void\]\()?Write-Utf8NoBomIfChanged -Path \$AgySkillsConfigTarget "
                r"-Content \$AgySkillsContent\)?$",
                text,
            ), script
        else:
            assert re.search(
                r"\$AgySkillsConfigTarget,?\s+(?:-Content\s+)?"
                r"\(\(\$agySkillsPayload \| ConvertTo-Json",
                text,
                re.IGNORECASE,
            ), script

    bootstrap = (reset_dir / "01_wsl_bootstrap.sh").read_text(encoding="utf-8")
    assert 'REPO_ROOT="${1:-${TIER0_REPO_ROOT:-$HOME/noesis}}"' in bootstrap
    assert 'SKILLS_JSON="$HOME/.gemini/config/skills.json"' in bootstrap
    printf = re.search(
        r"""(?m)^printf '(\{"entries":.*\})\\n' "\$\{REPO_ROOT%/\}" >"\$SKILLS_TMP"$""", bootstrap
    )
    assert printf is not None
    assert 'mv -f "$SKILLS_TMP" "$SKILLS_JSON"' in bootstrap
    (entry,) = json.loads(printf.group(1).replace("%s", "/mnt/z/noesis"))["entries"]
    assert set(entry) == {"path", "include_only"}
    assert entry["path"] == "/mnt/z/noesis/.claude/skills"
    spines["01_wsl_bootstrap.sh"] = entry["include_only"]

    assert len({tuple(spine) for spine in spines.values()}) == 1, spines
    (spine,) = {tuple(spine) for spine in spines.values()}
    locked = {
        item["skill"]
        for item in json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text("utf-8"))[
            "skills"
        ]
    }
    assert len(spine) == 7 and set(spine) <= locked
    for name in spine:
        assert (REPO_ROOT / ".claude" / "skills" / name / "SKILL.md").is_file(), name

    # Both 01_wsl_bootstrap.sh and 02_runtimes_agy_orca_setup.ps1 provision
    # ~/.gemini/antigravity-cli/settings.json with Orchestrator (Neon) defaults
    # without ever touching the AGY Desktop config store.
    ps1_02 = (reset_dir / "02_runtimes_agy_orca_setup.ps1").read_text(encoding="utf-8")
    for text in (bootstrap, ps1_02):
        assert "antigravity-cli" in text
        assert "settings.json" in text
        assert "gemini-pro-orchestrator-neon" in text
        assert "gemini-4-neon" in text
        assert "gemini-4-hydrogen" in text
        assert ".gemini/config/config.json" not in text
        assert ".gemini\\config\\config.json" not in text
        assert "config/config.json" not in text
        assert 'Join-Path $AgyConfigDir "config.json"' not in text

    # Atomic unique-temp replacement and non-object JSON backup invariants in both scripts.
    assert "tempfile.mkstemp(" in bootstrap
    assert "os.chmod(tmp_path," in bootstrap
    assert "stat.S_IMODE(" in bootstrap
    assert "valid_agy_object" in bootstrap
    assert "Guid]::NewGuid()" in ps1_02
    assert "[System.IO.File]::Replace(" in ps1_02
    assert "[System.IO.File]::Move(" in ps1_02
    assert "PSCustomObject" in ps1_02
    assert ".bak-invalid-" in ps1_02


def test_wsl_bootstrap_settings_atomic_mode_preservation_and_non_object_backup(
    tmp_path: Path,
) -> None:
    """Verify 01_wsl_bootstrap.sh preserves 0600 mode and backs up non-object JSON atomically."""
    if os.name == "nt":
        return
    import stat as stat_mod

    bootstrap = (REPO_ROOT / "scripts" / "grand_reset" / "01_wsl_bootstrap.sh").read_text(
        encoding="utf-8"
    )
    match = re.search(r"<<'PYEOF'\n(.*?)\nPYEOF", bootstrap, re.S)
    assert match is not None, "Missing embedded Python block in 01_wsl_bootstrap.sh"
    py_block = match.group(1)

    # 1. Existing 0600 JSON object preserves user keys AND 0600 permissions under umask 022.
    fake_home = tmp_path / "home_mode"
    cli_dir = fake_home / ".gemini" / "antigravity-cli"
    cli_dir.mkdir(parents=True)
    settings_path = cli_dir / "settings.json"
    settings_path.write_text(
        json.dumps({"customUserKey": "preserve-me", "model": "old-model"}) + "\n",
        encoding="utf-8",
    )
    settings_path.chmod(0o600)

    env = dict(os.environ, HOME=fake_home.as_posix())
    old_umask = os.umask(0o022)
    try:
        proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-c",
                py_block,
                (tmp_path / "venv").as_posix(),
                REPO_ROOT.as_posix(),
                (tmp_path / "data").as_posix(),
                (tmp_path / "state").as_posix(),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        os.umask(old_umask)
    assert proc.returncode == 0, proc.stderr
    updated = json.loads(settings_path.read_text(encoding="utf-8"))
    assert updated["customUserKey"] == "preserve-me"
    assert updated["model"] == "gemini-pro-orchestrator-neon"
    assert updated["enableTerminalSandbox"] is True
    assert updated["allowNonWorkspaceAccess"] is False
    assert updated["orchestrator"] == {
        "planner": "gemini-4-neon-xhigh",
        "executor": "gemini-4-hydrogen-high",
    }
    assert stat_mod.S_IMODE(settings_path.stat().st_mode) == 0o600
    assert list(cli_dir.glob("*.tmp")) == []

    # 2. Valid non-object JSON (array) is backed up to .bak-invalid-* instead of silently discarded,
    # and permissions stay 0600.
    fake_home_bad = tmp_path / "home_non_object"
    cli_dir_bad = fake_home_bad / ".gemini" / "antigravity-cli"
    cli_dir_bad.mkdir(parents=True)
    bad_settings = cli_dir_bad / "settings.json"
    bad_payload = '["not", "a", "json", "object"]\n'
    bad_settings.write_text(bad_payload, encoding="utf-8")
    bad_settings.chmod(0o600)

    env_bad = dict(os.environ, HOME=fake_home_bad.as_posix())
    old_umask = os.umask(0o022)
    try:
        proc_bad = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-c",
                py_block,
                (tmp_path / "venv").as_posix(),
                REPO_ROOT.as_posix(),
                (tmp_path / "data").as_posix(),
                (tmp_path / "state").as_posix(),
            ],
            env=env_bad,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        os.umask(old_umask)
    assert proc_bad.returncode == 0, proc_bad.stderr
    backups = list(cli_dir_bad.glob("settings.json.bak-invalid-*"))
    assert len(backups) == 1, f"Expected 1 non-object backup file, found {backups}"
    assert backups[0].read_text(encoding="utf-8") == bad_payload
    recovered = json.loads(bad_settings.read_text(encoding="utf-8"))
    assert isinstance(recovered, dict)
    assert recovered["model"] == "gemini-pro-orchestrator-neon"
    assert stat_mod.S_IMODE(bad_settings.stat().st_mode) == 0o600
    assert list(cli_dir_bad.glob("*.tmp")) == []


def test_7role_multi_runtime_worker_parity_and_read_only_gatekeeper(tmp_path: Path) -> None:
    """Verify 9/9 multi-runtime worker parity (historical test name preserved for ADR bindings)."""
    expected_roles = sorted(p.stem for p in (REPO_ROOT / ".claude" / "agents").glob("*.md"))
    assert len(expected_roles) == 9
    assert "paper-gatekeeper" in expected_roles

    # 1. All 9 Codex project-level worker definitions parse cleanly with zero parent-only keys;
    #    project .codex/config.toml enforces sandbox_mode + 16 disabled_tools (write + off-node).
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text("utf-8"))
    assert codex_cfg["sandbox_mode"] == "workspace-write"
    assert (
        "stage_semi_auto_order_preset"
        in codex_cfg["mcp_servers"]["nautilus-engine"]["disabled_tools"]
    )
    xerj_disabled = set(codex_cfg["mcp_servers"]["xerj"]["disabled_tools"])
    assert {
        "xerj_memory_store",
        "xerj_hub_ask",
        "xerj_hub_def",
        "xerj_hybrid_search",
        "xerj_search",
    }.issubset(xerj_disabled)
    assert "manage_adr" in codex_cfg["mcp_servers"]["codebase-memory"]["disabled_tools"]

    sync_mod = _load_script_module("sync_manifest_worker_parity", "scripts/sync_manifest.py")
    canonical_fm = {role: fm for role, fm, *_ in sync_mod._load_canonical_claude_agents(REPO_ROOT)}

    codex_agents_dir = REPO_ROOT / ".codex" / "agents"
    codex_files = sorted(codex_agents_dir.glob("*.toml"))
    assert [p.stem for p in codex_files] == expected_roles
    forbidden_parent_keys = {"sandbox_mode", "approval_policy", "model_provider", "mcp_servers"}
    for path in codex_files:
        raw = path.read_text(encoding="utf-8")
        doc = tomllib.loads(raw)
        assert doc["name"] == path.stem
        assert doc["description"].strip()
        assert doc["model"] == "gpt-6.3-astra"
        assert doc["model_reasoning_effort"] == canonical_fm[path.stem]["effort"]
        assert "AGENTS.md" in doc["developer_instructions"]
        assert not (forbidden_parent_keys & set(doc.keys())), path.name
        assert not bool(doc.get("hooks"))
        assert not bool(doc.get("features", {}).get("hooks"))
        assert "api.alpaca.markets" not in raw
        if path.stem == "paper-gatekeeper":
            assert doc.get("features", {}).get("shell_tool") is False

    # 2. OpenCode V2 defines the exact same 9 roles with steps, lane denies, default-deny GK,
    #    native Lane-1 default model, and loopback API-key-only providers.omniroute (zero combos).
    opencode_cfg = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    assert opencode_cfg.get("plugins") == []
    assert opencode_cfg.get("model") == {"providerID": "google-ai-plan", "model": "gemini-4-neon"}
    assert (
        opencode_cfg.get("providers", {}).get("omniroute", {}).get("settings", {}).get("baseURL")
        == "http://127.0.0.1:20128/v1"
    )
    omni_models = opencode_cfg.get("providers", {}).get("omniroute", {}).get("models", {})
    assert not any(str(k).startswith("auto/") or str(k).startswith("combo/") for k in omni_models)
    assert "plugin" not in opencode_cfg
    assert "provider" not in opencode_cfg
    assert "agent" not in opencode_cfg
    assert "instructions" not in opencode_cfg
    oc_agents = opencode_cfg.get("agents")
    assert isinstance(oc_agents, dict)
    assert sorted(oc_agents.keys()) == expected_roles
    for role_name in expected_roles:
        assert oc_agents[role_name].get("steps") == canonical_fm[role_name]["maxTurns"]
    gk_perms = oc_agents["paper-gatekeeper"].get("permissions")
    assert isinstance(gk_perms, list) and gk_perms
    assert gk_perms[0] == {"action": "*", "resource": "*", "effect": "deny"}
    for forbidden_act in sync_mod._OPENCODE_GATEKEEPER_MUST_BE_DENIED_ACTIONS:
        assert sync_mod.eval_opencode_effective_permission(gk_perms, forbidden_act) == "deny", (
            f"OpenCode paper-gatekeeper must deny {forbidden_act}"
        )
    assert sync_mod.eval_opencode_effective_permission(gk_perms, "read", ".env") == "deny"
    assert (
        sync_mod.eval_opencode_effective_permission(gk_perms, "read", "src/tier0_sota/risk.py")
        == "allow"
    )

    # 3. OMP (.omp/agents/*.md) defines all 9 roles with paper-gatekeeper strictly read-only.
    omp_agents_dir = REPO_ROOT / ".omp" / "agents"
    omp_files = sorted(omp_agents_dir.glob("*.md"))
    assert [p.stem for p in omp_files] == expected_roles
    for path in omp_files:
        fm = sync_mod._parse_markdown_frontmatter(path)
        assert fm["name"] == path.stem
        assert str(fm["description"]).strip()
        assert fm["thinkingLevel"] == canonical_fm[path.stem]["effort"]
        assert not bool(fm.get("hooks"))
        if path.stem != "tier0-grand-central":
            assert not fm.get("spawns")
        if path.stem == "paper-gatekeeper":
            tools = fm["tools"]
            assert tools == ["read", "find", "grep", "glob", "ast_grep"]
            assert set(tools).issubset(sync_mod._OMP_GATEKEEPER_PURE_INSPECTION_TOOLS)

    # 4. sync_manifest emits 4-runtime 9/9 worker parity + honest enforcement breakdown.
    llm_doc = sync_mod.build_llm_harness_manifest(REPO_ROOT)
    parity = llm_doc["runtime_worker_parity"]
    assert parity["canonical_roles"] == expected_roles
    assert parity["claude_agents"] == "9/9"
    assert parity["codex_agents"] == "9/9"
    assert parity["opencode_agents"] == "9/9"
    assert parity["omp_agents"] == "9/9"
    assert parity["generated_from_claude_source"] is True
    assert parity["paper_gatekeeper_read_only_enforced"] is True
    assert set(parity["paper_gatekeeper_enforcement"].keys()) == {
        "claude",
        "codex",
        "opencode",
        "omp",
        "pi",
        "gemini",
        "antigravity",
    }

    # Weakening OpenCode paper-gatekeeper (including adding bash=allow) must fail closed.
    weakened_oc = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    weakened_oc["agents"]["paper-gatekeeper"]["permissions"] = []
    with pytest.raises(ValueError, match="paper-gatekeeper"):
        sync_mod._verify_runtime_worker_parity(REPO_ROOT, expected_roles, weakened_oc)

    bash_allow_oc = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    bash_allow_oc["agents"]["paper-gatekeeper"]["permissions"].append(
        {"action": "bash", "resource": "*", "effect": "allow"}
    )
    with pytest.raises(ValueError, match="paper-gatekeeper"):
        sync_mod._verify_runtime_worker_parity(REPO_ROOT, expected_roles, bash_allow_oc)

    # Strict Claude frontmatter bypass test: removing Bash from disallowedTools while leaving
    # the word 'Bash' in the markdown prose body MUST fail closed.
    for rel_dir in (".claude/agents", ".codex/agents", ".omp/agents"):
        shutil.copytree(REPO_ROOT / rel_dir, tmp_path / rel_dir)
    shutil.copy2(REPO_ROOT / "upstream-map.toml", tmp_path / "upstream-map.toml")

    claude_gk = tmp_path / ".claude" / "agents" / "paper-gatekeeper.md"
    orig_claude_gk = claude_gk.read_text(encoding="utf-8")
    bypassed_claude_gk = (
        orig_claude_gk.replace(", Bash,", ",") + "\nNote: Bash mentioned in prose.\n"
    )
    claude_gk.write_text(bypassed_claude_gk, encoding="utf-8")
    with pytest.raises(ValueError, match="frontmatter read-only violation"):
        sync_mod._verify_runtime_worker_parity(tmp_path, expected_roles, opencode_cfg)
    claude_gk.write_text(orig_claude_gk, encoding="utf-8")

    # OMP pure-inspection allowlist test: `lsp` AND stateful `memory_edit` MUST fail closed.
    omp_gk = tmp_path / ".omp" / "agents" / "paper-gatekeeper.md"
    orig_omp_gk = omp_gk.read_text(encoding="utf-8")
    for bad_tool in ("lsp", "memory_edit"):
        omp_gk.write_text(
            orig_omp_gk.replace("- ast_grep", f"- ast_grep\n  - {bad_tool}"),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="READ_ONLY_TOOL_NAMES"):
            sync_mod._verify_runtime_worker_parity(tmp_path, expected_roles, opencode_cfg)


def test_zizmor_gates_use_pedantic_persona() -> None:
    """ADR-0018: the just recipe, the prek hook and both CI jobs run zizmor's pedantic persona."""
    justfile = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s+zizmor --offline --persona=pedantic \.\s*$", justfile)
    hooks = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (zizmor_hook,) = [
        hook
        for repo in hooks["repos"]
        if repo["repo"] == "https://github.com/zizmorcore/zizmor-pre-commit"
        for hook in repo["hooks"]
    ]
    assert "--persona=pedantic" in zizmor_hook["args"]
    assert "--offline" in zizmor_hook["args"]
    security = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "security.yml").read_text(encoding="utf-8")
    )
    steps = [
        step
        for job in security["jobs"].values()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("zizmorcore/zizmor-action@")
    ]
    assert len(steps) == 2
    assert all(step["with"]["persona"] == "pedantic" for step in steps)


def test_compose_l6_portal_commands_and_loopback_ports() -> None:
    """Each L6 portal runs its upstream CLI and is published on loopback only."""
    from importlib.metadata import entry_points

    services = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    )["services"]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {(pkg["name"], pkg["version"]) for pkg in lock["package"]}
    console_scripts = {ep.name: ep for ep in entry_points(group="console_scripts")}
    any_host = "0.0.0.0"  # noqa: S104 - container side of the port; the host side is 127.0.0.1
    # service: (upstream CLI, subcommand words, flag values, container port, host port)
    portals: dict[str, tuple[str, list[str], dict[str, str], int, int]] = {
        "mlflow": (
            "mlflow",
            ["server"],
            {
                "--backend-store-uri": "sqlite:////state/mlflow/mlflow.db",
                "--artifacts-destination": "/state/mlflow/mlartifacts",
                "--default-artifact-root": "mlflow-artifacts:/",
                "--host": any_host,
                "--port": "5000",
                "--workers": "1",
            },
            5000,
            15000,
        ),
        "optuna-dashboard": (
            "optuna-dashboard",
            ["sqlite:////state/mlflow/optuna.db"],
            {"--host": any_host, "--port": "8080"},
            8080,
            18080,
        ),
        "dagster-webserver": (
            "dagster-webserver",
            [],
            {"-w": "/var/dagster_home/workspace.yaml", "-h": any_host, "-p": "3000"},
            3000,
            13000,
        ),
        "inspect-view": (
            "inspect",
            ["view", "start"],
            {"--host": any_host, "--port": "7575"},
            7575,
            17575,
        ),
        "zensical": ("zensical", ["serve"], {"--dev-addr": f"{any_host}:8000"}, 8000, 18010),
    }
    for name, (cli, words, flags, container_port, host_port) in portals.items():
        svc = services[name]
        command = [str(part) for part in svc["command"]]
        assert svc["image"] == "tier0-sota-research:latest", name
        assert command[: 1 + len(words)] == [cli, *words], name
        for flag, value in flags.items():
            assert command.count(flag) == 1, (name, flag)
            assert command[command.index(flag) + 1] == value, (name, flag)
        # The CLI is the console script of a distribution installed at its uv.lock version.
        dist = console_scripts[cli].dist
        assert dist is not None, cli
        assert (re.sub(r"[-_.]+", "-", dist.name).lower(), dist.version) in locked, cli
        assert svc["ports"] == [f"127.0.0.1:{host_port}:{container_port}"], name
        assert f"http://127.0.0.1:{container_port}/" in " ".join(svc["healthcheck"]["test"]), name

    mlflow_cmd = [str(part) for part in services["mlflow"]["command"]]
    assert "--serve-artifacts" in mlflow_cmd

    xerj = services["xerj"]
    assert xerj["build"]["dockerfile"] == "docker/Dockerfile.xerj"
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.xerj").read_text(encoding="utf-8")
    assert re.findall(r"(?m)^ENTRYPOINT\s+(.+?)\s*$", dockerfile) == ['["/usr/local/bin/xerj"]']
    assert xerj["command"][xerj["command"].index("--data-dir") + 1] == "/data"
    assert xerj["ports"] == ["127.0.0.1:19200:9200"]
    assert "http://127.0.0.1:9200/" in " ".join(xerj["healthcheck"]["test"])


def test_duckdb_ui_dropin_binds_ledgers_read_only() -> None:
    """The DuckDB UI unit sees the paper ledgers only as read-only view catalogs."""
    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES, _duckdb_filename

    manifests = "@TIER0_DATA_ROOT@/manifests"
    dropin = (REPO_ROOT / "docker" / "duckdb-ui" / "paper-farm.conf").read_text(encoding="utf-8")
    assert "%h" not in dropin
    assert "/mnt/z" not in dropin
    lines = [
        line.strip()
        for line in dropin.splitlines()
        if line.strip() and not line.lstrip().startswith(("#", ";"))
    ]
    assert lines[0] == "[Service]"
    binds: dict[str, str] = {}
    for line in lines[1:]:
        key, _, value = line.partition("=")
        # Read-only bind mounts only: no BindPaths, ReadWritePaths or other directives.
        assert key == "BindReadOnlyPaths", line
        source, _, target = value.partition(":")
        assert target not in binds, line
        binds[target] = source
    assert binds == {
        f"{manifests}/paper_lane_pa1.duckdb": f"{manifests}/paper_farm_ui/pa1.duckdb",
        f"{manifests}/paper_lane_pa2.duckdb": f"{manifests}/paper_farm_ui/pa2.duckdb",
        f"{manifests}/paper_lane_pa3.duckdb": f"{manifests}/paper_farm_ui/pa3.duckdb",
        f"{manifests}/tv_sota_pack/tv_half_auto_audit.duckdb": (
            f"{manifests}/paper_farm_ui/tv_audit.duckdb"
        ),
    }
    # The shadowed paths are the ledgers the paper-farm lanes write.
    lane_ledgers = {f"{manifests}/{_duckdb_filename(account)}" for account in ALPACA_LANE_PROFILES}
    assert lane_ledgers == {target for target in binds if "/paper_lane_" in target}

    script = (REPO_ROOT / "scripts" / "configure_paper_farm_ui.sh").read_text(encoding="utf-8")
    assert "for lane in pa1 pa2 pa3; do" in script
    assert "for ledger in paper_wire_orders paper_tca_fills; do" in script
    views = re.findall(r"CREATE OR REPLACE VIEW (\S+) AS SELECT \* FROM read_parquet\(", script)
    assert views == ["$ledger", "tv_staged_presets"]
    assert '"$repo_root/docker/duckdb-ui/paper-farm.conf"' in script
    assert "/etc/systemd/system/tier0-duckdb-ui.service.d/paper-farm.conf" in script
    # The script builds the view catalogs only; it never opens a lane ledger.
    assert "paper_lane_" not in script


def test_test_report_recipe_pins_allure_versions() -> None:
    """Both test-report recipes run one exact Allure 3 CLI and the locked allure-pytest."""
    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    bodies = _just_recipe_bodies(just_txt, "test-report")
    assert set(bodies) == {"unix", "windows"}
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {pkg["name"]: pkg["version"] for pkg in lock["package"]}
    plugin_pin = f"allure-pytest=={locked['allure-pytest']}"
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["dependency-groups"]["test-reports"] == [plugin_pin]
    cli_specs: set[str] = set()
    for os_name, body in bodies.items():
        assert re.findall(r"--with (allure-pytest==\S+)", body) == [plugin_pin], os_name
        assert "--alluredir=" in body and "--junitxml=" in body, os_name
        specs = re.findall(r"\bnpx --yes (allure@\S+) awesome ", body)
        assert len(specs) == 1 and "--single-file" in body, os_name
        cli_specs.update(specs)
    assert len(cli_specs) == 1, f"Allure CLI pins differ across platforms: {cli_specs}"
    assert re.fullmatch(r"allure@3\.\d+\.\d+", cli_specs.pop())


def test_clean_legacy_hooks_sh_dry_run_and_surgical_preservation(tmp_path: Path) -> None:
    """Verify clean_legacy_hooks.sh strips legacy & OMC/OMX residue, preserving Orca/native."""
    script_path = REPO_ROOT / "scripts" / "grand_reset" / "clean_legacy_hooks.sh"
    assert script_path.is_file(), f"Missing {script_path}"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "clean_legacy_hooks.sh must use LF line endings"
    text = raw_bytes.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert all(port in text for port in LIVE_PORTS)

    if os.name == "nt":
        return

    bash_exe = shutil.which("bash")
    assert bash_exe is not None
    syn = subprocess.run([bash_exe, "-n", str(script_path)], capture_output=True, text=True)
    assert syn.returncode == 0, f"bash -n failed: {syn.stderr}"

    sc_exe = shutil.which("shellcheck")
    if sc_exe is not None:
        sc = subprocess.run([sc_exe, str(script_path)], capture_output=True, text=True)
        assert sc.returncode == 0, f"shellcheck failed:\n{sc.stdout}\n{sc.stderr}"

    fake_home = tmp_path / "fake_home"
    (fake_home / ".claude").mkdir(parents=True)
    (fake_home / ".gemini" / "config").mkdir(parents=True)
    (fake_home / ".codex").mkdir(parents=True)
    (fake_home / ".config" / "opencode").mkdir(parents=True)
    legacy_dir = fake_home / ".claude" / "plugins" / "cache" / "openai-codex"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "stale.txt").write_text("legacy", encoding="utf-8")

    # Retired legacy OMC & OMX cache dirs MUST be cleaned alongside openai-codex.
    omc_cache_dir = (
        fake_home / ".claude" / "plugins" / "cache" / "omc" / "oh-my-claudecode" / "5.8.9"
    )
    omc_cache_dir.mkdir(parents=True)
    (omc_cache_dir / "hooks.json").write_text("{}", encoding="utf-8")
    omx_cache_dir = (
        fake_home / ".codex" / "plugins" / "cache" / "oh-my-codex-local" / "oh-my-codex" / "0.22.29"
    )
    omx_cache_dir.mkdir(parents=True)
    (omx_cache_dir / "hooks.json").write_text("{}", encoding="utf-8")
    omc_cfg_dir = fake_home / ".config" / "omc"
    omc_cfg_dir.mkdir(parents=True)
    (omc_cfg_dir / "state.json").write_text("{}", encoding="utf-8")
    claude_omc_cfg_dir = fake_home / ".config" / "claude-omc"
    claude_omc_cfg_dir.mkdir(parents=True)
    (claude_omc_cfg_dir / "state.json").write_text("{}", encoding="utf-8")
    omx_user_cache_dir = fake_home / ".cache" / "oh-my-codex"
    omx_user_cache_dir.mkdir(parents=True)
    (omx_user_cache_dir / "state.json").write_text("{}", encoding="utf-8")

    # Native omp & Orca directories MUST be strictly preserved.
    omp_cfg_file = fake_home / ".omp" / "agent" / "config.json"
    omp_cfg_file.parent.mkdir(parents=True)
    omp_cfg_file.write_text('{"omp": true}\n', encoding="utf-8")
    orca_hook_file = fake_home / ".orca" / "agent-hooks" / "claude-stop.sh"
    orca_hook_file.parent.mkdir(parents=True)
    orca_hook_file.write_text("#!/usr/bin/env sh\n", encoding="utf-8")

    legacy_slug = "tier0" + "-quant"
    claude_cfg = {
        "model": "opus",
        "statusLine": {"type": "command", "command": "echo ok"},
        "enabledPlugins": {
            "codex@openai-codex": True,
            "oh-my-claudecode@omc": True,
            "oh-my-claude-sisyphus@omc": True,
            "oh-my-codex@oh-my-codex-local": True,
            "my-safe-plugin": True,
            "oh-my-pi@omp": True,
        },
        "hooks": {
            "Stop": [
                {
                    "matcher": "",
                    "hooks": [
                        {
                            "type": "command",
                            "command": (
                                f"sh {fake_home}/.orca/agent-hooks/claude-stop.sh "
                                "orca-agent-hook-form=2"
                            ),
                        },
                        {
                            "type": "command",
                            "command": (
                                f"node {fake_home}/.claude/plugins/cache/omc/"
                                "oh-my-claudecode/5.8.9/hooks/run.mjs"
                            ),
                        },
                        {
                            "type": "command",
                            "command": f"python3 {fake_home}/scripts/harness_directive_hook.py",
                        },
                        {
                            "type": "command",
                            "command": f"bash /mnt/z/{legacy_slug}/scripts/hook.sh",
                        },
                        {
                            "type": "command",
                            "command": "echo tier0-quant-falsification-check",
                        },
                        {
                            "type": "command",
                            "command": "/usr/local/bin/rtk-rewrite.sh",
                        },
                    ],
                }
            ]
        },
    }
    orca_root = f"{fake_home}/.orca/agent-hooks"
    gemini_cfg = {
        "hooks": {
            "SessionEnd": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": f'ORCA_AGENT_HOOK_ROOT="{orca_root}" sh hook.sh',
                        },
                        {
                            "type": "command",
                            "command": f"python3 {fake_home}/scripts/harness_directive_hook.py",
                        },
                    ]
                }
            ]
        }
    }
    agy_hooks_cfg = {
        "orca-status": {
            "PreInvocation": [
                {"type": "command", "command": f"/bin/sh {orca_root}/antigravity-hook.sh"},
                {"type": "command", "command": f"/bin/sh {fake_home}/bin/agy-native-check.sh"},
            ]
        }
    }
    codex_hooks = {
        "hooks": {
            "Stop": [
                {"type": "command", "command": f"{orca_root}/codex-stop.sh"},
                {"type": "command", "command": f"{fake_home}/bin/codex-native-audit.sh"},
                {
                    "type": "command",
                    "command": (
                        f"node {fake_home}/.codex/plugins/cache/oh-my-codex-local/"
                        "oh-my-codex/0.22.29/hooks/stop.mjs"
                    ),
                },
                {"type": "command", "command": "/usr/local/bin/rtk hook"},
            ]
        }
    }
    opencode_v1 = {
        "model": {"providerID": "omniroute", "model": "auto/best-coding"},
        "providers": {"omniroute": {"baseURL": "http://127.0.0.1:20128/v1"}},
        "agent": {"hephaestus": {"description": "legacy"}},
        "plugin": ["legacy-plugin"],
        "instructions": ["AGENTS.md"],
    }

    claude_path = fake_home / ".claude" / "settings.json"
    gemini_path = fake_home / ".gemini" / "settings.json"
    agy_hooks_path = fake_home / ".gemini" / "config" / "hooks.json"
    codex_path = fake_home / ".codex" / "hooks.json"
    opencode_path = fake_home / ".config" / "opencode" / "opencode.json"

    claude_path.write_text(json.dumps(claude_cfg, indent=2) + "\n", encoding="utf-8")
    gemini_path.write_text(json.dumps(gemini_cfg, indent=2) + "\n", encoding="utf-8")
    agy_hooks_path.write_text(json.dumps(agy_hooks_cfg, indent=2) + "\n", encoding="utf-8")
    codex_path.write_text(json.dumps(codex_hooks, indent=2) + "\n", encoding="utf-8")
    opencode_path.write_text(json.dumps(opencode_v1, indent=2) + "\n", encoding="utf-8")

    # 1. --dry-run must detect all legacy items (including retired OMC/OMX) without mutating files.
    dry = subprocess.run(
        [bash_exe, str(script_path), "--dry-run", "--home", str(fake_home)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, f"--dry-run failed: {dry.stderr}\n{dry.stdout}"
    assert "CLEAN_LEGACY_HOOKS_OK=1 mode=dry-run" in dry.stdout
    assert "files_changed=4" in dry.stdout
    assert "legacy_entries_found=14" in dry.stdout
    assert "orca_hooks_preserved=4" in dry.stdout
    assert "dirs_found=6" in dry.stdout
    assert "upstream_omc_omx_preserved" not in dry.stdout
    assert legacy_dir.is_dir()
    assert omc_cache_dir.is_dir()
    assert omx_cache_dir.is_dir()
    assert omc_cfg_dir.is_dir()
    assert claude_omc_cfg_dir.is_dir()
    assert omx_user_cache_dir.is_dir()
    assert omp_cfg_file.is_file()
    assert orca_hook_file.is_file()
    assert json.loads(claude_path.read_text(encoding="utf-8")) == claude_cfg

    # 2. --apply must surgically strip legacy & retired OMC/OMX residue, migrate OpenCode V2,
    #    create backups, and strictly preserve official Orca + native/non-legacy user hooks + omp.
    applied = subprocess.run(
        [bash_exe, str(script_path), "--apply", "--home", str(fake_home)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert applied.returncode == 0, f"--apply failed: {applied.stderr}\n{applied.stdout}"
    assert "CLEAN_LEGACY_HOOKS_OK=1 mode=apply" in applied.stdout
    assert "files_changed=4" in applied.stdout
    assert "legacy_entries_found=14" in applied.stdout
    assert "orca_hooks_preserved=4" in applied.stdout
    assert "dirs_found=6" in applied.stdout
    assert "upstream_omc_omx_preserved" not in applied.stdout
    assert not legacy_dir.exists()
    assert not (fake_home / ".claude" / "plugins" / "cache" / "omc").exists()
    assert not (fake_home / ".codex" / "plugins" / "cache" / "oh-my-codex-local").exists()
    assert not omc_cfg_dir.exists()
    assert not claude_omc_cfg_dir.exists()
    assert not omx_user_cache_dir.exists()
    assert omp_cfg_file.is_file()
    assert orca_hook_file.is_file()

    cleaned_claude = json.loads(claude_path.read_text(encoding="utf-8"))
    assert cleaned_claude["model"] == "opus"
    assert cleaned_claude["statusLine"] == {"type": "command", "command": "echo ok"}
    assert cleaned_claude["enabledPlugins"] == {
        "my-safe-plugin": True,
        "oh-my-pi@omp": True,
    }
    stop_hooks = cleaned_claude["hooks"]["Stop"][0]["hooks"]
    assert len(stop_hooks) == 2
    assert ".orca/agent-hooks/claude-stop.sh" in stop_hooks[0]["command"]
    assert "tier0-quant-falsification-check" in stop_hooks[1]["command"]

    cleaned_gemini = json.loads(gemini_path.read_text(encoding="utf-8"))
    gem_hooks = cleaned_gemini["hooks"]["SessionEnd"][0]["hooks"]
    assert len(gem_hooks) == 1
    assert "ORCA_AGENT_HOOK_ROOT" in gem_hooks[0]["command"]
    assert json.loads(agy_hooks_path.read_text(encoding="utf-8")) == agy_hooks_cfg

    cleaned_codex = json.loads(codex_path.read_text(encoding="utf-8"))
    assert len(cleaned_codex["hooks"]["Stop"]) == 2
    assert ".orca/agent-hooks/codex-stop.sh" in cleaned_codex["hooks"]["Stop"][0]["command"]
    assert "codex-native-audit.sh" in cleaned_codex["hooks"]["Stop"][1]["command"]

    cleaned_oc = json.loads(opencode_path.read_text(encoding="utf-8"))
    assert cleaned_oc["plugins"] == []
    assert cleaned_oc["model"] == {"providerID": "omniroute", "model": "auto/best-coding"}
    assert cleaned_oc["providers"] == {"omniroute": {"baseURL": "http://127.0.0.1:20128/v1"}}
    for v1_key in ("agent", "plugin", "instructions"):
        assert v1_key not in cleaned_oc

    assert list((fake_home / ".claude").glob("settings.json.bak-clean-legacy-hooks-*"))

    # 3. Second --apply run must be an idempotent no-op.
    second = subprocess.run(
        [bash_exe, str(script_path), "--apply", "--home", str(fake_home)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, f"idempotent --apply failed: {second.stderr}\n{second.stdout}"
    assert "files_changed=0 legacy_entries_found=0 orca_hooks_preserved=4 dirs_found=0" in (
        second.stdout
    )
    assert "upstream_omc_omx_preserved" not in second.stdout


def test_grand_reset_powershell_omc_omx_removal_and_verification(tmp_path: Path) -> None:
    """Verify PowerShell setup/verify scripts purge OMC/OMX while preserving Orca/native/omp."""
    setup_ps1 = REPO_ROOT / "scripts" / "grand_reset" / "02_runtimes_agy_orca_setup.ps1"
    verify_ps1 = REPO_ROOT / "scripts" / "grand_reset" / "verify_grand_reset.ps1"
    setup_txt = setup_ps1.read_text(encoding="utf-8")
    verify_txt = verify_ps1.read_text(encoding="utf-8")

    # 1. Static / contract checks across both PowerShell scripts.
    for label, txt in (
        ("02_runtimes_agy_orca_setup.ps1", setup_txt),
        ("verify_grand_reset.ps1", verify_txt),
    ):
        for required in (
            "oh-my-claudecode",
            "oh-my-claude-sisyphus",
            "oh-my-codex",
            "oh-my-codex-local",
            "codex@openai-codex",
            "claude-omc",
            "enabledPlugins",
            ".orca",
            "agent-hooks",
        ):
            assert required in txt, f"{label} missing retired OMC/OMX or Orca token {required!r}"
        assert "oh-my-pi" not in txt or "oh-my-pi (.omp" in txt, (
            f"{label} must never target oh-my-pi/omp for removal"
        )
        assert '(Join-Path $HomeDir ".omp")' not in txt
        assert '(Join-Path $ProfileRoot ".omp")' not in txt

    for fn in (
        "function Test-IsLegacyUserHookCommand",
        "function Test-IsLegacyPluginKey",
        "function Invoke-ScrubClaudeSettingsLegacyHooks",
    ):
        assert fn in setup_txt, f"02_runtimes_agy_orca_setup.ps1 missing {fn}"
    assert "function Test-UserLegacyHooksClean" in verify_txt
    assert "$LegacyHookCaches" in setup_txt
    assert "$LegacyPluginKeyPattern" in setup_txt
    assert "$UserLegacyPluginKeyRx" in verify_txt

    pwsh_exe = _resolve_pwsh_exe()
    if os.name == "nt":
        assert pwsh_exe is not None
    if pwsh_exe is None:
        return

    # 2. Live pwsh AST extraction + end-to-end execution in tmp_path fake home.
    fake_home = tmp_path / "ps_fake_home"
    (fake_home / ".claude").mkdir(parents=True)
    (fake_home / ".gemini" / "config").mkdir(parents=True)
    (fake_home / ".codex").mkdir(parents=True)

    retired_dirs = [
        fake_home / ".claude" / "plugins" / "cache" / "openai-codex",
        fake_home / ".claude" / "plugins" / "cache" / "omc",
        fake_home / ".codex" / "plugins" / "cache" / "oh-my-codex-local",
        fake_home / ".config" / "omc",
        fake_home / ".config" / "claude-omc",
        fake_home / ".cache" / "oh-my-codex",
    ]
    for rdir in retired_dirs:
        rdir.mkdir(parents=True)
        (rdir / "residue.txt").write_text("retired", encoding="utf-8")

    omp_cfg_file = fake_home / ".omp" / "agent" / "config.json"
    omp_cfg_file.parent.mkdir(parents=True)
    omp_cfg_file.write_text('{"omp": true}\n', encoding="utf-8")
    orca_hook_file = fake_home / ".orca" / "agent-hooks" / "claude-stop.sh"
    orca_hook_file.parent.mkdir(parents=True)
    orca_hook_file.write_text("#!/usr/bin/env sh\n", encoding="utf-8")

    orca_root = f"{fake_home}/.orca/agent-hooks"
    claude_cfg = {
        "model": "opus",
        "enabledPlugins": {
            "codex@openai-codex": True,
            "oh-my-claudecode@omc": True,
            "oh-my-claude-sisyphus@omc": True,
            "oh-my-codex@oh-my-codex-local": True,
            "my-safe-plugin": True,
            "oh-my-pi@omp": True,
        },
        "hooks": {
            "Stop": [
                {
                    "matcher": "",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"sh {orca_root}/claude-stop.sh orca-agent-hook-form=2",
                        },
                        {
                            "type": "command",
                            "command": (
                                f"node {fake_home}/.claude/plugins/cache/omc/"
                                "oh-my-claudecode/5.8.9/hooks/run.mjs"
                            ),
                        },
                        {
                            "type": "command",
                            "command": "node /opt/oh-my-claude-sisyphus/hook.mjs",
                        },
                        {
                            "type": "command",
                            "command": f"python3 {fake_home}/scripts/harness_directive_hook.py",
                        },
                        {
                            "type": "command",
                            "command": "echo tier0-quant-falsification-check",
                        },
                        {
                            "type": "command",
                            "command": "/usr/local/bin/rtk-rewrite.sh",
                        },
                    ],
                }
            ]
        },
    }
    codex_cfg = {
        "hooks": {
            "Stop": [
                {"type": "command", "command": f"{orca_root}/codex-stop.sh"},
                {"type": "command", "command": f"{fake_home}/bin/codex-native-audit.sh"},
                {
                    "type": "command",
                    "command": (
                        f"node {fake_home}/.codex/plugins/cache/oh-my-codex-local/"
                        "oh-my-codex/0.22.29/hooks/stop.mjs"
                    ),
                },
                {"type": "command", "command": "/usr/local/bin/rtk hook"},
            ]
        }
    }
    agy_hooks_cfg = {
        "orca-status": {
            "PreInvocation": [
                {"type": "command", "command": f"/bin/sh {orca_root}/antigravity-hook.sh"},
                {"type": "command", "command": f"/bin/sh {fake_home}/bin/agy-native-check.sh"},
                {
                    "type": "command",
                    "command": "node /tmp/oh-my-claudecode/hooks/pre.mjs",
                },
            ]
        }
    }
    gemini_cfg = {
        "hooks": {
            "SessionEnd": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": f'ORCA_AGENT_HOOK_ROOT="{orca_root}" sh hook.sh',
                        },
                        {
                            "type": "command",
                            "command": "echo gemini-native-session-end",
                        },
                        {
                            "type": "command",
                            "command": "node /tmp/oh-my-codex/hooks/end.mjs",
                        },
                    ]
                }
            ]
        }
    }

    claude_path = fake_home / ".claude" / "settings.json"
    codex_path = fake_home / ".codex" / "hooks.json"
    agy_hooks_path = fake_home / ".gemini" / "config" / "hooks.json"
    gemini_path = fake_home / ".gemini" / "settings.json"

    claude_orig_text = json.dumps(claude_cfg, indent=2) + "\n"
    claude_path.write_text(claude_orig_text, encoding="utf-8")
    codex_path.write_text(json.dumps(codex_cfg, indent=2) + "\n", encoding="utf-8")
    agy_hooks_path.write_text(json.dumps(agy_hooks_cfg, indent=2) + "\n", encoding="utf-8")
    gemini_path.write_text(json.dumps(gemini_cfg, indent=2) + "\n", encoding="utf-8")

    harness_ps1 = tmp_path / "run_ps_omc_omx_test.ps1"
    harness_ps1.write_text(
        "\n".join(
            [
                "Set-StrictMode -Version Latest",
                "$ErrorActionPreference = 'Stop'",
                "$ns = 'System.Management.Automation.Language'",
                "$parser = [System.Management.Automation.Language.Parser]",
                "$tok = $null; $err = $null",
                f"$setupAst = $parser::ParseFile('{setup_ps1}', [ref]$tok, [ref]$err)",
                "if ($err.Count -gt 0) { throw ('02 parse errors: ' + ($err | Out-String)) }",
                "$tok2 = $null; $err2 = $null",
                f"$verifyAst = $parser::ParseFile('{verify_ps1}', [ref]$tok2, [ref]$err2)",
                "if ($err2.Count -gt 0) { throw ('verify parse errors: ' + ($err2 | Out-String)) }",
                "function Load-AstAssign($ast, [string]$varName) {",
                '    $t = [type]"$ns.AssignmentStatementAst"',
                "    $node = $ast.FindAll({ param($n) ($n -is $t) -and",
                "        ($n.Left.Extent.Text -eq $varName) }, $true) | Select-Object -First 1",
                '    if ($null -eq $node) { throw "Missing assignment $varName" }',
                "    return $node.Extent.Text",
                "}",
                "function Load-AstFunc($ast, [string]$fnName) {",
                '    $t = [type]"$ns.FunctionDefinitionAst"',
                "    $node = $ast.FindAll({ param($n) ($n -is $t) -and",
                "        ($n.Name -eq $fnName) }, $true) | Select-Object -First 1",
                '    if ($null -eq $node) { throw "Missing function $fnName" }',
                "    return $node.Extent.Text",
                "}",
                f"$HomeDir = '{fake_home}'",
                "$ClaudeDir = Join-Path $HomeDir '.claude'",
                "$CodexDir = Join-Path $HomeDir '.codex'",
                "$AgyDir = Join-Path $HomeDir '.gemini'",
                "$AgyConfigDir = Join-Path $AgyDir 'config'",
                "$Timestamp = '20261206T000000Z'",
                "$setupVars = @(",
                "    '$LegacyHookCaches', '$OrcaHookPattern',",
                "    '$LegacyHookPattern', '$LegacyPluginKeyPattern'",
                ")",
                "foreach ($v in $setupVars) { Invoke-Expression (Load-AstAssign $setupAst $v) }",
                "$setupFns = @(",
                "    'Get-HookEntryCommandText', 'Test-IsLegacyUserHookCommand',",
                "    'Test-IsLegacyPluginKey', 'Invoke-ScrubClaudeSettingsLegacyHooks',",
                "    'Save-BackupIfExists', 'Write-Utf8NoBom'",
                ")",
                "foreach ($f in $setupFns) { Invoke-Expression (Load-AstFunc $setupAst $f) }",
                "$verifyVars = @(",
                "    '$OrcaHookAllowRx', '$UserLegacyHookRx', '$UserLegacyPluginKeyRx'",
                ")",
                "foreach ($v in $verifyVars) { Invoke-Expression (Load-AstAssign $verifyAst $v) }",
                "$verifyFns = @('Get-VerifyHookCommandText', 'Test-UserLegacyHooksClean')",
                "foreach ($f in $verifyFns) { Invoke-Expression (Load-AstFunc $verifyAst $f) }",
                "$claudeFile = Join-Path $ClaudeDir 'settings.json'",
                "$codexFile = Join-Path $CodexDir 'hooks.json'",
                "$agyFile = Join-Path $AgyConfigDir 'hooks.json'",
                "$geminiFile = Join-Path $AgyDir 'settings.json'",
                "$scrub = Get-Command Invoke-ScrubClaudeSettingsLegacyHooks",
                "$verifyBefore = Test-UserLegacyHooksClean -ProfileRoot $HomeDir",
                "$dryClaude = & $scrub -SettingsPath $claudeFile -CheckOnly",
                "$claudeAfterDry = Get-Content -LiteralPath $claudeFile -Raw -Encoding UTF8",
                "$applyClaude = & $scrub -SettingsPath $claudeFile",
                "$applyCodex = & $scrub -SettingsPath $codexFile -IsDedicatedHooksFile",
                "$applyAgy = & $scrub -SettingsPath $agyFile -IsDedicatedHooksFile",
                "$applyGemini = & $scrub -SettingsPath $geminiFile",
                "$removedDirs = 0",
                "foreach ($legacyPath in $LegacyHookCaches) {",
                "    if (Test-Path -LiteralPath $legacyPath) {",
                "        Remove-Item -LiteralPath $legacyPath -Recurse -Force",
                "        $removedDirs++",
                "    }",
                "}",
                "$verifyAfter = Test-UserLegacyHooksClean -ProfileRoot $HomeDir",
                "$secondClaude = & $scrub -SettingsPath $claudeFile",
                "$secondCodex = & $scrub -SettingsPath $codexFile -IsDedicatedHooksFile",
                "$bakFile = Join-Path $ClaudeDir 'settings.json.bak-grand-reset-20261206T000000Z'",
                "$bakContent = Get-Content -LiteralPath $bakFile -Raw -Encoding UTF8",
                "[ordered]@{",
                "    verifyBefore = $verifyBefore",
                "    dryClaude = $dryClaude",
                "    dryUnchanged = ($claudeAfterDry -eq $bakContent)",
                "    applyClaude = $applyClaude",
                "    applyCodex = $applyCodex",
                "    applyAgy = $applyAgy",
                "    applyGemini = $applyGemini",
                "    removedDirs = $removedDirs",
                "    verifyAfter = $verifyAfter",
                "    secondClaude = $secondClaude",
                "    secondCodex = $secondCodex",
                "} | ConvertTo-Json -Depth 10 -Compress",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(  # noqa: S603
        [pwsh_exe, "-NoProfile", "-File", str(harness_ps1)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pwsh failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    res = json.loads(proc.stdout)

    # Before cleanup: verify_grand_reset.ps1 must flag hooks, plugin keys, and cache dirs.
    assert res["verifyBefore"]["Clean"] is False
    assert res["verifyBefore"]["LegacyHookHits"] == 8
    assert res["verifyBefore"]["LegacyPluginHits"] == 4
    assert res["verifyBefore"]["LegacyCacheHits"] == 6
    assert res["verifyBefore"]["TotalLegacyHits"] == 18
    assert res["verifyBefore"]["OrcaHooksPreserved"] == 4

    # CheckOnly dry-run must detect Claude hooks + plugin keys without mutating the file.
    assert res["dryClaude"]["Changed"] is True
    assert res["dryClaude"]["LegacyFound"] == 8
    assert res["dryClaude"]["LegacyPluginsFound"] == 4
    assert res["dryClaude"]["OrcaPreserved"] == 1
    assert res["dryUnchanged"] is True

    # Apply scrub must clean all 4 user configs and remove all 6 retired OMC/OMX cache dirs.
    assert res["applyClaude"]["LegacyFound"] == 8
    assert res["applyClaude"]["LegacyPluginsFound"] == 4
    assert res["applyCodex"]["LegacyFound"] == 2
    assert res["applyAgy"]["LegacyFound"] == 1
    assert res["applyGemini"]["LegacyFound"] == 1
    assert res["removedDirs"] == 6

    # After cleanup: verify_grand_reset.ps1 must pass with 0 legacy hits and 4 Orca hooks preserved.
    assert res["verifyAfter"]["Clean"] is True
    assert res["verifyAfter"]["LegacyHookHits"] == 0
    assert res["verifyAfter"]["LegacyPluginHits"] == 0
    assert res["verifyAfter"]["LegacyCacheHits"] == 0
    assert res["verifyAfter"]["TotalLegacyHits"] == 0
    assert res["verifyAfter"]["OrcaHooksPreserved"] == 4

    # Second scrub must be idempotent.
    assert res["secondClaude"]["Changed"] is False
    assert res["secondClaude"]["LegacyFound"] == 0
    assert res["secondCodex"]["Changed"] is False
    assert res["secondCodex"]["LegacyFound"] == 0

    # Disk checks: retired cache dirs gone, omp/Orca intact, native hooks & safe plugins preserved.
    for rdir in retired_dirs:
        assert not rdir.exists(), f"Retired cache dir not removed: {rdir}"
    assert omp_cfg_file.is_file()
    assert orca_hook_file.is_file()
    assert (fake_home / ".claude" / "settings.json.bak-grand-reset-20261206T000000Z").is_file()

    cleaned_claude = json.loads(claude_path.read_text(encoding="utf-8"))
    assert cleaned_claude["model"] == "opus"
    assert cleaned_claude["enabledPlugins"] == {
        "my-safe-plugin": True,
        "oh-my-pi@omp": True,
    }
    stop_hooks = cleaned_claude["hooks"]["Stop"][0]["hooks"]
    assert len(stop_hooks) == 2
    assert ".orca/agent-hooks/claude-stop.sh" in stop_hooks[0]["command"]
    assert "tier0-quant-falsification-check" in stop_hooks[1]["command"]

    cleaned_codex = json.loads(codex_path.read_text(encoding="utf-8"))
    assert len(cleaned_codex["hooks"]["Stop"]) == 2
    assert ".orca/agent-hooks/codex-stop.sh" in cleaned_codex["hooks"]["Stop"][0]["command"]
    assert "codex-native-audit.sh" in cleaned_codex["hooks"]["Stop"][1]["command"]

    cleaned_agy = json.loads(agy_hooks_path.read_text(encoding="utf-8"))
    assert len(cleaned_agy["orca-status"]["PreInvocation"]) == 2
    assert "antigravity-hook.sh" in cleaned_agy["orca-status"]["PreInvocation"][0]["command"]
    assert "agy-native-check.sh" in cleaned_agy["orca-status"]["PreInvocation"][1]["command"]

    cleaned_gemini = json.loads(gemini_path.read_text(encoding="utf-8"))
    gem_hooks = cleaned_gemini["hooks"]["SessionEnd"][0]["hooks"]
    assert len(gem_hooks) == 2
    assert "ORCA_AGENT_HOOK_ROOT" in gem_hooks[0]["command"]
    assert "gemini-native-session-end" in gem_hooks[1]["command"]

    for cfg_file in (claude_path, codex_path, agy_hooks_path, gemini_path):
        body = cfg_file.read_text(encoding="utf-8")
        for retired_tok in (
            "oh-my-claudecode",
            "oh-my-claude-sisyphus",
            "oh-my-codex",
            "codex@openai-codex",
            "harness_directive_hook",
            "rtk-rewrite",
        ):
            assert retired_tok not in body, f"{cfg_file} still contains {retired_tok!r}"


def test_full_powershell_setup_and_bash_ordinary_entry_parity(tmp_path: Path) -> None:
    """Verify full 02_runtimes_agy_orca_setup.ps1 vs clean_legacy_hooks.sh parity."""
    setup_ps1 = REPO_ROOT / "scripts" / "grand_reset" / "02_runtimes_agy_orca_setup.ps1"
    verify_ps1 = REPO_ROOT / "scripts" / "grand_reset" / "verify_grand_reset.ps1"
    clean_sh = REPO_ROOT / "scripts" / "grand_reset" / "clean_legacy_hooks.sh"

    pwsh_exe = _resolve_pwsh_exe()
    if os.name == "nt":
        assert pwsh_exe is not None
    bash_exe = shutil.which("bash")
    run_bash = os.name != "nt" and bash_exe is not None
    if pwsh_exe is None and not run_bash:
        pytest.skip("Neither pwsh nor bash available")

    retired_rel_dirs = (
        ".claude/plugins/cache/openai-codex",
        ".claude/plugins/cache/omc",
        ".codex/plugins/cache/oh-my-codex-local",
        ".config/omc",
        ".config/claude-omc",
        ".cache/oh-my-codex",
    )
    profile_rel_paths = (
        ".claude/settings.json",
        ".codex/hooks.json",
        ".gemini/config/hooks.json",
        ".gemini/settings.json",
    )
    native_rel_files = (
        ".omp/agent/config.json",
        ".orca/agent-hooks/claude-stop.sh",
        ".pi/agent/settings.json",
        ".config/opencode/opencode.json",
    )

    def _build_nested_obj(depth: int, leaf: str) -> dict[str, Any]:
        node: Any = leaf
        for level in range(depth, 0, -1):
            node = {f"level_{level}": node}
        return cast(dict[str, Any], node)

    deep_user_obj = _build_nested_obj(14, "preserved-depth-14-leaf")

    def _seed_home(home: Path) -> dict[str, bytes]:
        (home / ".claude").mkdir(parents=True)
        (home / ".codex").mkdir(parents=True)
        (home / ".gemini" / "config").mkdir(parents=True)
        (home / ".omp" / "agent").mkdir(parents=True)
        (home / ".orca" / "agent-hooks").mkdir(parents=True)
        (home / ".pi" / "agent").mkdir(parents=True)
        (home / ".config" / "opencode").mkdir(parents=True)

        for rel in retired_rel_dirs:
            rdir = home / rel
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "residue.txt").write_text("retired\n", encoding="utf-8")

        (home / ".omp" / "agent" / "config.json").write_text('{"omp": true}\n', encoding="utf-8")
        (home / ".orca" / "agent-hooks" / "claude-stop.sh").write_text(
            "#!/usr/bin/env sh\n", encoding="utf-8"
        )
        (home / ".pi" / "agent" / "settings.json").write_text(
            '{"piNative": true}\n', encoding="utf-8"
        )
        (home / ".config" / "opencode" / "opencode.json").write_text(
            json.dumps(
                {
                    "$schema": "https://opencode.ai/config.json",
                    "plugins": [],
                    "model": "omniroute/auto/best-coding",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        orca_root = f"{home}/.orca/agent-hooks"
        claude_cfg = {
            "model": "opus",
            "statusLine": {"type": "command", "command": "echo ok"},
            "enabledPlugins": {
                "codex@openai-codex": True,
                "oh-my-claudecode@omc": True,
                "oh-my-claude-sisyphus@omc": True,
                "oh-my-codex@oh-my-codex-local": True,
                "safe@test": True,
                "oh-my-pi@omp": True,
            },
            "hooks": {
                "Stop": [
                    {
                        "matcher": "",
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"sh {orca_root}/claude-stop.sh orca-agent-hook-form=2",
                            },
                            {
                                "type": "command",
                                "command": (
                                    f"node {home}/.claude/plugins/cache/omc/"
                                    "oh-my-claudecode/5.8.9/hooks/run.mjs"
                                ),
                            },
                            {
                                "type": "command",
                                "command": "node /opt/oh-my-claude-sisyphus/hook.mjs",
                            },
                            {
                                "type": "command",
                                "command": f"python3 {home}/scripts/harness_directive_hook.py",
                            },
                            {
                                "type": "command",
                                "command": "echo tier0-quant-falsification-check",
                            },
                            {
                                "type": "command",
                                "command": "/usr/local/bin/rtk-rewrite.sh",
                            },
                        ],
                    }
                ]
            },
        }
        codex_cfg = {
            "hooks": {
                "Stop": [
                    {"type": "command", "command": f"{orca_root}/codex-stop.sh"},
                    {"type": "command", "command": f"{home}/bin/codex-native-audit.sh"},
                    {
                        "type": "command",
                        "command": (
                            f"node {home}/.codex/plugins/cache/oh-my-codex-local/"
                            "oh-my-codex/0.22.29/hooks/stop.mjs"
                        ),
                    },
                    {"type": "command", "command": "/usr/local/bin/rtk hook"},
                ]
            }
        }
        agy_hooks_cfg = {
            "orca-status": {
                "PreInvocation": [
                    {"type": "command", "command": f"/bin/sh {orca_root}/antigravity-hook.sh"},
                    {"type": "command", "command": f"/bin/sh {home}/bin/agy-native-check.sh"},
                    {"type": "command", "command": "node /tmp/oh-my-claudecode/hooks/pre.mjs"},
                ]
            }
        }
        gemini_cfg = {
            "theme": "dark",
            "userMeta": {"owner": "parity-check", "deepNest": deep_user_obj},
            "enabledPlugins": {
                "codex@openai-codex": True,
                "oh-my-claudecode@omc": True,
                "oh-my-claude-sisyphus@omc": True,
                "oh-my-codex@oh-my-codex-local": True,
                "safe@test": True,
                "oh-my-pi@omp": True,
            },
            "hooks": {
                "SessionEnd": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": f'ORCA_AGENT_HOOK_ROOT="{orca_root}" sh hook.sh',
                            },
                            {
                                "type": "command",
                                "command": "echo gemini-native-session-end",
                            },
                            {
                                "type": "command",
                                "command": "node /tmp/oh-my-codex/hooks/end.mjs",
                            },
                            {
                                "type": "command",
                                "command": f"python3 {home}/scripts/harness_directive_hook.py",
                            },
                        ]
                    }
                ]
            },
        }

        originals: dict[str, bytes] = {}
        for rel, payload in (
            (".claude/settings.json", claude_cfg),
            (".codex/hooks.json", codex_cfg),
            (".gemini/config/hooks.json", agy_hooks_cfg),
            (".gemini/settings.json", gemini_cfg),
        ):
            target = home / rel
            raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            target.write_bytes(raw)
            originals[rel] = raw
        return originals

    def _snapshot_files(root: Path, *, exclude_backups: bool = False) -> dict[str, bytes]:
        snap: dict[str, bytes] = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if exclude_backups and ".bak-" in path.name:
                continue
            snap[rel] = path.read_bytes()
        return snap

    def _assert_cleaned_profiles(
        home: Path,
        originals: dict[str, bytes],
        *,
        bak_glob_prefix: str,
        expect_gemini_repo_merge: bool,
    ) -> None:
        for rel in retired_rel_dirs:
            assert not (home / rel).exists(), f"Retired dir still exists: {rel}"

        cleaned_claude = json.loads((home / ".claude/settings.json").read_text(encoding="utf-8"))
        assert cleaned_claude["model"] == "opus"
        assert cleaned_claude["statusLine"] == {"type": "command", "command": "echo ok"}
        assert cleaned_claude["enabledPlugins"] == {"safe@test": True, "oh-my-pi@omp": True}
        claude_hooks = cleaned_claude["hooks"]["Stop"][0]["hooks"]
        assert len(claude_hooks) == 2
        assert ".orca/agent-hooks/claude-stop.sh" in claude_hooks[0]["command"]
        assert "tier0-quant-falsification-check" in claude_hooks[1]["command"]

        cleaned_codex = json.loads((home / ".codex/hooks.json").read_text(encoding="utf-8"))
        assert len(cleaned_codex["hooks"]["Stop"]) == 2
        assert ".orca/agent-hooks/codex-stop.sh" in cleaned_codex["hooks"]["Stop"][0]["command"]
        assert "codex-native-audit.sh" in cleaned_codex["hooks"]["Stop"][1]["command"]

        cleaned_agy = json.loads((home / ".gemini/config/hooks.json").read_text(encoding="utf-8"))
        agy_list = cleaned_agy["orca-status"]["PreInvocation"]
        assert len(agy_list) == 2
        assert "antigravity-hook.sh" in agy_list[0]["command"]
        assert "agy-native-check.sh" in agy_list[1]["command"]

        cleaned_gemini = json.loads((home / ".gemini/settings.json").read_text(encoding="utf-8"))
        assert cleaned_gemini["theme"] == "dark"
        assert cleaned_gemini["userMeta"] == {
            "owner": "parity-check",
            "deepNest": deep_user_obj,
        }
        assert cleaned_gemini["enabledPlugins"] == {"safe@test": True, "oh-my-pi@omp": True}
        gem_hooks = cleaned_gemini["hooks"]["SessionEnd"][0]["hooks"]
        assert len(gem_hooks) == 2
        assert "ORCA_AGENT_HOOK_ROOT" in gem_hooks[0]["command"]
        assert "gemini-native-session-end" in gem_hooks[1]["command"]
        if expect_gemini_repo_merge:
            assert cleaned_gemini["context"] == {"fileName": ["AGENTS.md", "GEMINI.md"]}
            assert set(cleaned_gemini["mcpServers"]) == {
                "codebase-memory",
                "xerj",
                "nautilus-engine",
                "edgartools",
            }

        for rel in profile_rel_paths:
            body = (home / rel).read_text(encoding="utf-8")
            for retired_tok in (
                "oh-my-claudecode",
                "oh-my-claude-sisyphus",
                "oh-my-codex",
                "codex@openai-codex",
                "harness_directive_hook",
                "rtk-rewrite",
                "/rtk hook",
            ):
                assert retired_tok not in body, f"{rel} still contains {retired_tok!r}"
            target = home / rel
            baks = sorted(target.parent.glob(f"{target.name}.{bak_glob_prefix}*"))
            assert len(baks) == 1, f"Expected exactly 1 backup for {rel}, got {baks}"
            assert baks[0].read_bytes() == originals[rel], f"Backup bytes mismatch for {rel}"

    checked_homes: list[Path] = []

    if run_bash:
        assert bash_exe is not None
        bash_home = tmp_path / "bash_home"
        bash_originals = _seed_home(bash_home)
        bash_before_dry = _snapshot_files(bash_home)
        bash_native_before = {rel: (bash_home / rel).read_bytes() for rel in native_rel_files}

        dry_bash = subprocess.run(  # noqa: S603
            [bash_exe, str(clean_sh), "--dry-run", "--home", str(bash_home)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry_bash.returncode == 0, dry_bash.stdout + dry_bash.stderr
        assert "CLEAN_LEGACY_HOOKS_OK=1 mode=dry-run" in dry_bash.stdout
        assert "files_changed=4" in dry_bash.stdout
        assert "orca_hooks_preserved=4" in dry_bash.stdout
        assert "dirs_found=6" in dry_bash.stdout
        assert _snapshot_files(bash_home) == bash_before_dry

        apply_bash_1 = subprocess.run(  # noqa: S603
            [bash_exe, str(clean_sh), "--apply", "--home", str(bash_home)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert apply_bash_1.returncode == 0, apply_bash_1.stdout + apply_bash_1.stderr
        assert "CLEAN_LEGACY_HOOKS_OK=1 mode=apply" in apply_bash_1.stdout
        _assert_cleaned_profiles(
            bash_home,
            bash_originals,
            bak_glob_prefix="bak-clean-legacy-hooks-",
            expect_gemini_repo_merge=False,
        )
        for rel, orig_bytes in bash_native_before.items():
            assert (bash_home / rel).read_bytes() == orig_bytes

        bash_after_1_all = _snapshot_files(bash_home, exclude_backups=False)
        apply_bash_2 = subprocess.run(  # noqa: S603
            [bash_exe, str(clean_sh), "--apply", "--home", str(bash_home)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert apply_bash_2.returncode == 0, apply_bash_2.stdout + apply_bash_2.stderr
        assert "files_changed=0 legacy_entries_found=0 orca_hooks_preserved=4 dirs_found=0" in (
            apply_bash_2.stdout
        )
        assert _snapshot_files(bash_home, exclude_backups=False) == bash_after_1_all
        checked_homes.append(bash_home)

    if pwsh_exe is not None:
        ps_home = tmp_path / "ps_home"
        ps_originals = _seed_home(ps_home)
        ps_before_dry = _snapshot_files(ps_home)
        ps_native_before = {rel: (ps_home / rel).read_bytes() for rel in native_rel_files}

        ps_env = {k: v for k, v in os.environ.items() if k != "EDGAR_IDENTITY"}
        ps_runner = tmp_path / "run_full_setup_02.ps1"
        ps_runner.write_text(
            "\n".join(
                [
                    "param([switch]$DryRun)",
                    "Set-StrictMode -Version Latest",
                    "$ErrorActionPreference = 'Stop'",
                    "function Get-NetTCPConnection { @() }",
                    "function orca {",
                    "    param([Parameter(ValueFromRemainingArguments=$true)]$Args)",
                    '    \'{"ok":true,"result":{"totalCount":0}}\'',
                    "}",
                    (
                        f"& '{setup_ps1}' -RepoRoot '{REPO_ROOT}' "
                        f"-HomeDir '{ps_home}' -SkipSkillsSync -DryRun:$DryRun"
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        dry_ps = subprocess.run(  # noqa: S603
            [pwsh_exe, "-NoProfile", "-File", str(ps_runner), "-DryRun"],
            env=ps_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry_ps.returncode == 0, dry_ps.stdout + dry_ps.stderr
        assert "[DRY-RUN]" in dry_ps.stdout
        assert "legacy=17" in dry_ps.stdout, dry_ps.stdout
        assert "orca_preserved=4" in dry_ps.stdout, dry_ps.stdout
        assert str(ps_home / ".gemini" / "settings.json") in dry_ps.stdout, dry_ps.stdout
        assert _snapshot_files(ps_home) == ps_before_dry

        apply_ps_1 = subprocess.run(  # noqa: S603
            [pwsh_exe, "-NoProfile", "-File", str(ps_runner)],
            env=ps_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert apply_ps_1.returncode == 0, apply_ps_1.stdout + apply_ps_1.stderr
        assert "[GRAND-RESET 02 OK]" in apply_ps_1.stdout
        assert "PurgedLegacy=23" in apply_ps_1.stdout, apply_ps_1.stdout
        assert "WARNING:" not in (apply_ps_1.stdout + apply_ps_1.stderr), (
            apply_ps_1.stdout + apply_ps_1.stderr
        )
        assert "truncated" not in (apply_ps_1.stdout + apply_ps_1.stderr).lower(), (
            apply_ps_1.stdout + apply_ps_1.stderr
        )
        _assert_cleaned_profiles(
            ps_home,
            ps_originals,
            bak_glob_prefix="bak-grand-reset-",
            expect_gemini_repo_merge=True,
        )
        for rel, orig_bytes in ps_native_before.items():
            assert (ps_home / rel).read_bytes() == orig_bytes

        # P3-1: Full-home snapshot (active files AND backup file set + mtimes) must be a
        # 100% byte-and-file-set no-op on repeat apply (zero extra .bak-* files).
        ps_after_1_all = _snapshot_files(ps_home, exclude_backups=False)
        ps_after_1_mtimes = {rel: (ps_home / rel).stat().st_mtime_ns for rel in ps_after_1_all}
        ps_baks_after_1 = sorted(
            p.relative_to(ps_home).as_posix() for p in ps_home.rglob("*.bak-grand-reset-*")
        )
        assert len(ps_baks_after_1) == 4, ps_baks_after_1

        apply_ps_2 = subprocess.run(  # noqa: S603
            [pwsh_exe, "-NoProfile", "-File", str(ps_runner)],
            env=ps_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert apply_ps_2.returncode == 0, apply_ps_2.stdout + apply_ps_2.stderr
        assert "[GRAND-RESET 02 OK]" in apply_ps_2.stdout
        assert "PurgedLegacy=0" in apply_ps_2.stdout, apply_ps_2.stdout
        assert "WARNING:" not in (apply_ps_2.stdout + apply_ps_2.stderr), (
            apply_ps_2.stdout + apply_ps_2.stderr
        )
        ps_after_2_all = _snapshot_files(ps_home, exclude_backups=False)
        second_all_identical = ps_after_2_all == ps_after_1_all
        assert second_all_identical is True, (
            set(ps_after_2_all) ^ set(ps_after_1_all),
            [k for k in ps_after_1_all if ps_after_2_all.get(k) != ps_after_1_all[k]],
        )
        ps_after_2_mtimes = {rel: (ps_home / rel).stat().st_mtime_ns for rel in ps_after_2_all}
        assert ps_after_2_mtimes == ps_after_1_mtimes
        ps_baks_after_2 = sorted(
            p.relative_to(ps_home).as_posix() for p in ps_home.rglob("*.bak-grand-reset-*")
        )
        assert ps_baks_after_2 == ps_baks_after_1
        gemini_baks = list((ps_home / ".gemini").glob("settings.json.bak-grand-reset-*"))
        assert len(gemini_baks) == 1, gemini_baks
        checked_homes.append(ps_home)

        # P2-2 fail-closed negative control: nesting deeper than 100 throws before overwriting.
        over_depth_home = tmp_path / "ps_over_depth_home"
        (over_depth_home / ".gemini").mkdir(parents=True)
        over_depth_target = over_depth_home / ".gemini" / "settings.json"
        over_depth_payload = {
            "theme": "dark",
            "tooDeep": _build_nested_obj(105, "over-100-leaf"),
        }
        over_depth_raw = (json.dumps(over_depth_payload) + "\n").encode("utf-8")
        over_depth_target.write_bytes(over_depth_raw)
        over_depth_runner = tmp_path / "run_over_depth_setup_02.ps1"
        over_depth_runner.write_text(
            "\n".join(
                [
                    "Set-StrictMode -Version Latest",
                    "$ErrorActionPreference = 'Stop'",
                    "function Get-NetTCPConnection { @() }",
                    "function orca {",
                    "    param([Parameter(ValueFromRemainingArguments=$true)]$Args)",
                    '    \'{"ok":true,"result":{"totalCount":0}}\'',
                    "}",
                    (
                        f"& '{setup_ps1}' -RepoRoot '{REPO_ROOT}' "
                        f"-HomeDir '{over_depth_home}' -SkipSkillsSync"
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        over_depth_proc = subprocess.run(  # noqa: S603
            [pwsh_exe, "-NoProfile", "-File", str(over_depth_runner)],
            env=ps_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert over_depth_proc.returncode != 0, over_depth_proc.stdout + over_depth_proc.stderr
        assert "truncated at depth 100" in (over_depth_proc.stdout + over_depth_proc.stderr)
        assert over_depth_target.read_bytes() == over_depth_raw

        # Verify verify_grand_reset.ps1 reports clean on both cleaned homes.
        verify_harness = tmp_path / "run_verify_clean.ps1"
        homes_ps_array = ", ".join(f"'{h}'" for h in checked_homes)
        verify_harness.write_text(
            "\n".join(
                [
                    "Set-StrictMode -Version Latest",
                    "$ErrorActionPreference = 'Stop'",
                    "$ns = 'System.Management.Automation.Language'",
                    "$parser = [System.Management.Automation.Language.Parser]",
                    "$tok = $null; $err = $null",
                    f"$verifyAst = $parser::ParseFile('{verify_ps1}', [ref]$tok, [ref]$err)",
                    "if ($err.Count -gt 0) { throw ($err | Out-String) }",
                    "function Load-AstAssign($ast, [string]$varName) {",
                    '    $t = [type]"$ns.AssignmentStatementAst"',
                    "    $node = $ast.FindAll({ param($n) ($n -is $t) -and",
                    "        ($n.Left.Extent.Text -eq $varName) }, $true) | Select-Object -First 1",
                    '    if ($null -eq $node) { throw "Missing assignment $varName" }',
                    "    return $node.Extent.Text",
                    "}",
                    "function Load-AstFunc($ast, [string]$fnName) {",
                    '    $t = [type]"$ns.FunctionDefinitionAst"',
                    "    $node = $ast.FindAll({ param($n) ($n -is $t) -and",
                    "        ($n.Name -eq $fnName) }, $true) | Select-Object -First 1",
                    '    if ($null -eq $node) { throw "Missing function $fnName" }',
                    "    return $node.Extent.Text",
                    "}",
                    "$vVars = @('$OrcaHookAllowRx', '$UserLegacyHookRx', '$UserLegacyPluginKeyRx')",
                    "foreach ($v in $vVars) {",
                    "    Invoke-Expression (Load-AstAssign $verifyAst $v)",
                    "}",
                    "foreach ($f in @('Get-VerifyHookCommandText', 'Test-UserLegacyHooksClean')) {",
                    "    Invoke-Expression (Load-AstFunc $verifyAst $f)",
                    "}",
                    "$out = [ordered]@{}",
                    f"foreach ($h in @({homes_ps_array})) {{",
                    "    $out[$h] = Test-UserLegacyHooksClean -ProfileRoot $h",
                    "}",
                    "$out | ConvertTo-Json -Depth 10 -Compress",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ver_proc = subprocess.run(  # noqa: S603
            [pwsh_exe, "-NoProfile", "-File", str(verify_harness)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ver_proc.returncode == 0, ver_proc.stdout + ver_proc.stderr
        ver_res = json.loads(ver_proc.stdout)
        for home in checked_homes:
            home_res = ver_res[str(home)]
            assert home_res["Clean"] is True, (home, home_res)
            assert home_res["LegacyHookHits"] == 0, (home, home_res)
            assert home_res["LegacyPluginHits"] == 0, (home, home_res)
            assert home_res["LegacyCacheHits"] == 0, (home, home_res)
            assert home_res["TotalLegacyHits"] == 0, (home, home_res)
            assert home_res["OrcaHooksPreserved"] == 4, (home, home_res)


def test_adr0029_live_tier_recipes_and_release_script() -> None:
    """Verify ADR-0029 cross-OS live recipes, frozen-release guardrails, and zero secret leaks."""
    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    recipes = {
        (name, os_name): body
        for os_name, name, body in re.findall(
            r"(?m)^\[(unix|windows)\]\n((?:live-[a-z0-9-]+|tv-confirm-live))[^\n:]*:\n"
            r"((?:    [^\n]*\n?)+)",
            just_txt,
        )
    }
    expected_names = (
        "live-key",
        "live-release",
        "live-self-check",
        "live-up",
        "live-down",
        "live-telemetry",
        "tv-confirm-live",
        "live-tier3",
    )
    for name in expected_names:
        assert (name, "unix") in recipes, f"justfile missing [unix] {name}"
        assert (name, "windows") in recipes, f"justfile missing [windows] {name}"
        combined = recipes[(name, "unix")] + recipes[(name, "windows")]
        for forbidden in ("--profile paper", "/mnt/z/noesis", "api.alpaca.markets", "9223"):
            assert forbidden not in combined, f"Forbidden {forbidden!r} in recipe {name}"

    # Read-only recipes never invoke fnox or contact any broker.
    for ro_name in ("live-telemetry", "live-tier3"):
        assert "fnox" not in recipes[(ro_name, "unix")]
        assert "fnox" not in recipes[(ro_name, "windows")]

    # live-key never passes secrets via argv, pipes, or files.
    key_body = recipes[("live-key", "unix")]
    assert "fnox set --global --profile live --provider age_live ALPACA_LIVE_API_KEY" in key_body
    assert "fnox set --global --profile live --provider age_live ALPACA_LIVE_SECRET_KEY" in key_body
    for forbidden in ("fnox exec", "fnox get", "--from-file", "set -x", "tee ", "read "):
        assert forbidden not in key_body, f"Forbidden {forbidden!r} in live-key"

    # Frozen-release live execution recipes verify release + ports + isolated fnox live profile.
    live_exec = (
        "fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY "
    )
    for exec_name, flag in (
        ("live-self-check", "--live-self-check"),
        ("live-up", "--supervise-live"),
        ("tv-confirm-live", "--confirm-tv-alert-live"),
    ):
        body = recipes[(exec_name, "unix")]
        assert "scripts/live_release.sh --verify" in body
        assert live_exec in body
        assert "TIER0_VENUE_PROFILE=ALPACA_LIVE_PRO_LINE_1000" in body
        assert flag in body
        assert all(port in body for port in LIVE_PORTS)

    assert "--live-tier3-status" in recipes[("live-tier3", "unix")]
    release_script = REPO_ROOT / "scripts" / "live_release.sh"
    assert release_script.is_file()
    assert "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" in (
        release_script.read_text(encoding="utf-8")
    )


def test_live_supervisor_starts_only_the_verified_frozen_release() -> None:
    unit = (REPO_ROOT / "docker/systemd/tier0-live-supervisor.service").read_text(encoding="utf-8")
    pre = unit.split("ExecStartPre=", 1)[1].splitlines()[0]
    assert "ss -H -lnt" in pre and 'test -z "$listeners"' in pre
    for port in (*LIVE_PORTS, "9223"):
        assert f"sport = :{port}" in pre
    # The guards and exec share one physical cwd. fnox cannot override the tier-3 hold.
    launch = unit.split("ExecStart=", 1)[1].split("[Install]", 1)[0]
    required_in_order = (
        ":/usr/bin/env bash -lc 'set -euo pipefail;",
        'cd -P "$HOME/tier0-live-releases/current"',
        'scripts/live_release.sh --verify "$PWD"',
        "sha256sum --check --status",
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  src/tier0_sota/risk.py",
        'PYTHONPATH="$PWD/src"',
        'FNOX_AGE_KEY_FILE="$HOME/.config/fnox/live-age.txt"',
        "u.find_spec(sys.argv[1]).origin",
        "tier0_sota src;",
        "fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY",
        "LIVE_EXECUTION_ENABLED=false",
        "TIER0_VENUE_PROFILE=ALPACA_LIVE_PRO_LINE_1000",
        "TIER0_DATA_ROOT=/mnt/z/sota-data",
        '"$HOME/noesis/.venv/bin/python" -P -B -m tier0_sota.live.runner --supervise-live',
    )
    for part in required_in_order:
        assert part in launch
        launch = launch.split(part, 1)[1]


def test_wave_c_self_healing_automation_observability_and_ci_parity() -> None:
    """Verify Wave C systemd tracking, Perold TCA alert, preflight timers, docker-up & CI gates."""
    import yaml

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "docker compose -p docker -f docker/compose.sota.yml --profile alerting up -d" in (
        just_text
    )
    assert (
        'docker compose -p docker -f \\"$HOME/noesis/docker/compose.sota.yml\\" --profile alerting'
        in (just_text)
    )
    assert "--profile '*'" in just_text
    assert "COMPOSE_BAKE=true" in just_text
    for op_recipe in (
        "stack-status",
        "engine-status",
        "stack-logs",
        "engine-logs",
        "docker-restart",
        "ibkr-up",
        "ibkr-down",
        "ibkr-ps",
        "finos-up",
        "finos-ps",
        "docker-audit",
        "docker-prune",
    ):
        assert set(_just_recipe_bodies(just_text, op_recipe)) == {"unix", "windows"}, op_recipe
    assert "l15-audit *args:" in just_text
    assert "scripts/generate_l15_audit.py" in just_text

    # All 19 tracked systemd unit/timer files have LF endings and pass systemd-analyze verify.
    systemd_dir = REPO_ROOT / "docker" / "systemd"
    expected_units = {
        "ibkr-paper-novnc.service",
        "tier0-compounding-loop.service",
        "tier0-compounding-loop.timer",
        "tier0-duckdb-ui.service",
        "tier0-early-mover-compound.service",
        "tier0-early-mover-compound.timer",
        "tier0-live-supervisor.service",
        "tier0-live-tier1-telemetry.service",
        "tier0-live-tier1-telemetry.timer",
        "tier0-marimo-workbench.service",
        "tier0-multi-runtime-convergence.service",
        "tier0-multi-runtime-convergence.timer",
        "tier0-paper-farm-execution.service",
        "tier0-paper-farm-observe.service",
        "tier0-paper-farm-observe.timer",
        "tier0-workstation-sota-guard.service",
        "tier0-workstation-sota-guard.timer",
        "tier0-wsl-cache-reclaim.service",
        "tier0-wsl-cache-reclaim.timer",
    }
    actual_units = {p.name for p in systemd_dir.iterdir() if p.suffix in {".service", ".timer"}}
    assert expected_units.issubset(actual_units), expected_units - actual_units
    for unit_name in sorted(expected_units):
        raw = (systemd_dir / unit_name).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {unit_name}"

    live_sup_text = (systemd_dir / "tier0-live-supervisor.service").read_text(encoding="utf-8")
    assert "live-age.txt" in live_sup_text
    assert "--no-defaults" in live_sup_text
    assert "tier0-live-releases/current" in live_sup_text
    assert "LIVE_EXECUTION_ENABLED=false" in live_sup_text
    assert "scripts/live_release.sh --verify" in live_sup_text
    assert all(port in live_sup_text for port in LIVE_PORTS)

    live_tel_text = (systemd_dir / "tier0-live-tier1-telemetry.service").read_text(encoding="utf-8")
    assert "live-age.txt" in live_tel_text
    assert "--no-defaults" in live_tel_text
    assert "scripts/refresh_live_tier1_telemetry.py" in live_tel_text
    assert "noesis-tier-model" not in live_tel_text
    assert "/fnox/age.txt" not in live_tel_text

    guard_text = (systemd_dir / "tier0-workstation-sota-guard.service").read_text(encoding="utf-8")
    assert "docker builder prune -f --reserved-space=10GB" in guard_text
    assert 'config get "$k"' in guard_text
    assert '[ "$val" = "false" ] || "$cbm" config set "$k" false' in guard_text
    duckdb_unit = (systemd_dir / "tier0-duckdb-ui.service").read_text(encoding="utf-8")
    assert "%h" not in duckdb_unit
    assert "scripts/configure_paper_farm_ui.sh" in duckdb_unit
    assert "docker/duckdb-ui/paper-farm.conf" in duckdb_unit

    sa_exe = shutil.which("systemd-analyze")
    if os.name != "nt" and sa_exe is not None:
        unit_paths = [str(systemd_dir / u) for u in sorted(expected_units)]
        sa = subprocess.run(
            [sa_exe, "verify", "--man=no", *unit_paths],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sa.returncode == 0, sa.stdout + sa.stderr

    # Prometheus rules: Perold liquid >=$10 abs(|IS|) > 8 bps primary breach + abs-aligned watch.
    rules_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "prometheus_rules.yml").read_text(encoding="utf-8")
    )
    rules_by_alert = {
        rule["alert"]: rule
        for group in rules_doc["groups"]
        for rule in group["rules"]
        if "alert" in rule
    }
    tca_rule = rules_by_alert["Tier0PaperTcaEnvelopeBreach"]
    assert tca_rule["labels"]["severity"] == "warning"
    assert (
        "max(abs(tier0_paper_farm_combined_tca_liquid_ge10_notional_weighted_is_bps)) > 8"
        in tca_rule["expr"]
    )
    assert (
        "max(abs(tier0_paper_farm_combined_tca_liquid_ge10_order_mean_is_bps)) > 8"
        in tca_rule["expr"]
    )

    watch_rule = rules_by_alert["Tier0PaperRawTcaMicrocapWatch"]
    assert watch_rule["labels"]["severity"] == "info"
    assert "max(abs(tier0_paper_farm_combined_tca_mean_is_bps)) > 8" in watch_rule["expr"]
    assert (
        "max(abs(tier0_paper_farm_combined_tca_liquid_ge10_notional_weighted_is_bps)) <= 8"
        in watch_rule["expr"]
    )
    assert (
        "max(abs(tier0_paper_farm_combined_tca_liquid_ge10_order_mean_is_bps)) <= 8"
        in watch_rule["expr"]
    )
    # Signed Perold envelope parity: both +12 bps and -12 bps breach while suppressing info watch.
    for liquid_val in (12.0, -12.0):
        assert abs(liquid_val) > 8.0
        assert not (abs(15.0) > 8.0 and abs(liquid_val) <= 8.0)
    assert abs(-12.0) > 8.0 and abs(-4.0) <= 8.0
    assert "Tier0LiveUnprotectedSharesDetected" in rules_by_alert
    assert "Tier0LiveSymbolUnprotectedShares" in rules_by_alert
    assert "Tier0LiveExtendedHoursUnprotected" in rules_by_alert
    assert (
        REPO_ROOT
        / "docker"
        / "grafana"
        / "dashboards"
        / "tier0-persymbol-performance-manifest.json"
    ).is_file()
    scratchpad_src = (REPO_ROOT / "docker" / "marimo" / "scratchpad.py").read_text(encoding="utf-8")
    assert "persymbol_manifest.duckdb" in scratchpad_src
    assert "enable_external_access" in scratchpad_src
    cfg_ui_src = (REPO_ROOT / "scripts" / "configure_paper_farm_ui.sh").read_text(encoding="utf-8")
    assert "persymbol_manifest.duckdb" in cfg_ui_src

    # preflight_resume.{sh,ps1} monitor 7 services + 7 timers (active, enabled, service Result)
    # and enforce Docker container health != unhealthy.
    preflight_text = (REPO_ROOT / "scripts" / "preflight_resume.sh").read_text(encoding="utf-8")
    assert '"tier0-paper-farm-execution"' in preflight_text
    assert '"tier0-openbb-odp"' in preflight_text
    assert '"tier0-openbb-odp-docker-bridge"' in preflight_text
    assert "SYSTEMD_TIMERS=(" in preflight_text
    assert "systemctl is-enabled" in preflight_text
    assert "systemctl show -p Result --value" in preflight_text
    assert "{{.Health}}" in preflight_text and "unhealthy" in preflight_text
    for timer_name in (
        "tier0-compounding-loop.timer",
        "tier0-early-mover-compound.timer",
        "tier0-live-tier1-telemetry.timer",
        "tier0-multi-runtime-convergence.timer",
        "tier0-paper-farm-observe.timer",
        "tier0-workstation-sota-guard.timer",
        "tier0-wsl-cache-reclaim.timer",
    ):
        assert timer_name in preflight_text, timer_name
    assert '"wsl_systemd_timers"' in preflight_text

    ps1_text = (REPO_ROOT / "scripts" / "preflight_resume.ps1").read_text(encoding="utf-8")
    assert '"tier0-paper-farm-execution"' in ps1_text
    assert '"tier0-openbb-odp"' in ps1_text
    assert '"tier0-openbb-odp-docker-bridge"' in ps1_text
    assert '"tier0-live-tier1-telemetry.timer"' in ps1_text
    assert '"tier0-multi-runtime-convergence.timer"' in ps1_text
    assert "{{.Health}}" in ps1_text and "unhealthy" in ps1_text
    assert "TIER0_TAILSCALE_HOST" in ps1_text
    assert "orca-serve.service" in ps1_text
    assert "tier0-marimo-workbench.service" not in ps1_text
    assert "$SystemdTimers = @(" in ps1_text
    assert 'Record-Gate -Name "wsl_systemd_timers"' in ps1_text
    assert "systemctl is-enabled" in ps1_text
    assert "systemctl show -p Result --value" in ps1_text

    gr03_text = (REPO_ROOT / "scripts" / "grand_reset" / "03_hosted_stack_tv_paper.ps1").read_text(
        encoding="utf-8"
    )
    assert gr03_text.count("--profile alerting") == 2

    # CI enforces shellcheck, systemd-analyze verify, and pinned Caddyfile validation.
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "shellcheck scripts/*.sh" in ci_text
    assert "systemd-analyze verify --man=no docker/systemd/*.service docker/systemd/*.timer" in (
        ci_text
    )
    assert (
        "caddy:2.11.9-alpine@sha256:003a97808e781aa9f7e75cc2f43d34d461099031faf5e20faefb9f61126836f0"
        in ci_text
    )
    assert "caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile" in ci_text


def test_just_stack_status_template_escaping() -> None:
    """Verify justfile stack-status uses string-literal escaping, never backtick execution."""
    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "{{`" not in just_txt
    unix_body = _just_recipe_bodies(just_txt, "stack-status")["unix"]
    expected_literal = 'fmt=\'table {{ "{{.Name}}" }}\\t{{ "{{.State}}" }}\\t{{ "{{.Status}}" }}\''
    assert expected_literal in unix_body
    assert "{{.Health}}" not in unix_body

    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    for subcmd, expected_out in (
        ("--show", "stack-status:"),
        ("--dry-run", r"fmt='table {{.Name}}\t{{.State}}\t{{.Status}}'"),
    ):
        proc = subprocess.run(
            [just_bin, subcmd, "stack-status"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"just {subcmd} stack-status failed: {proc.stderr}"
        assert expected_out in (proc.stdout + proc.stderr)


def _extract_parsed_urls(text: str) -> set[tuple[str, str, str, str]]:
    """Extract exact parsed (scheme, netloc, path, query) tuples from URLs in text."""
    from urllib.parse import urlparse

    return {
        (p.scheme, p.netloc, p.path, p.query)
        for token in re.findall(r"https?://[^\s'\"`]+", text)
        for p in (urlparse(token),)
    }


def test_ibkr_up_and_prod_sync_fail_closed_novnc_2fa_recipes() -> None:
    """Verify ibkr-up and prod-sync reference ibkr-paper-novnc/6080 and forbid live/CDP ports."""
    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    forbidden_ports = (*LIVE_PORTS, "9223")
    ibkr_url_tuple = ("http", "127.0.0.1:6080", "/vnc.html", "autoconnect=true")
    tv_url_tuple = ("https", "www.tradingview.com", "/chart/", "")
    alpaca_url_tuple = ("https", "app.alpaca.markets", "/", "")
    finos_url_tuple = ("http", "localhost:11420", "/", "")

    for recipe_name in ("ibkr-up", "prod-sync"):
        bodies = _just_recipe_bodies(just_txt, recipe_name)
        assert "unix" in bodies, f"justfile missing [unix] {recipe_name}"
        body = bodies["unix"]
        for port in forbidden_ports:
            assert port in body, f"{recipe_name} missing forbidden-port guard for {port}"
        assert "ibkr-paper-novnc.service" in body, f"{recipe_name} missing ibkr-paper-novnc.service"
        assert ibkr_url_tuple in _extract_parsed_urls(body), (
            f"{recipe_name} missing 6080/vnc.html?autoconnect=true"
        )
        assert "NOESIS_LOGIN_DRY_RUN" in body
        assert "setsid -f" in body

    login_bodies = _just_recipe_bodies(just_txt, "login-launch")
    assert set(login_bodies) == {"unix", "windows"}, (
        f"justfile must define [unix] and [windows] login-launch; got {sorted(login_bodies)}"
    )
    for os_name, body in login_bodies.items():
        for port in forbidden_ports:
            assert port in body, f"{os_name} login-launch missing forbidden-port guard for {port}"
        assert "LOGIN_LAUNCH_OK=1" in body, os_name
        parsed_urls = _extract_parsed_urls(body)
        assert ibkr_url_tuple in parsed_urls, os_name
        assert tv_url_tuple in parsed_urls, os_name
        assert alpaca_url_tuple in parsed_urls, os_name
        assert finos_url_tuple in parsed_urls, os_name


def test_ibkr_paper_novnc_loopback_passwordless_x_scripts_contract() -> None:
    """Verify loopback-only passwordless x11vnc X_SCRIPTS, noVNC unit, and zero embedded creds."""
    import shlex
    from urllib.parse import urlparse

    compose_path = REPO_ROOT / "docker" / "compose.ibkr-paper.yml"
    compose_raw = compose_path.read_text(encoding="utf-8")
    compose_doc = yaml.safe_load(compose_raw)
    assert isinstance(compose_doc, dict)
    assert compose_doc.get("name") == "ibkr-paper"

    svc = compose_doc["services"]["ibkr-paper"]
    env = svc["environment"]
    assert isinstance(env, dict)

    # Passwordless loopback-only x11vnc via upstream X_SCRIPTS; pin VNC_SERVER_PASSWORD and
    # VNC_SERVER_PASSWORD_FILE to "" so env_file can never re-enable passworded x11vnc or read
    # arbitrary container files.
    assert env.get("VNC_SERVER_PASSWORD") == ""
    assert env.get("VNC_SERVER_PASSWORD_FILE") == ""
    assert env.get("X_SCRIPTS") == "x-scripts"
    assert "paper4002" not in compose_raw
    assert "IBKR_VNC_PASSWORD" not in compose_raw
    for bad_secret in ("sk-", "PK", "AKIA", "AGE-SECRET-KEY-", "-----BEGIN"):
        assert bad_secret not in compose_raw

    # Local Openbox-enabled build derived from pinned upstream digest; service-level env_file is
    # omitted so zero unlisted or process-level keys can ever enter the container environment.
    # Pin pull_policy: never so cold hosts skip registry pull and build locally from Dockerfile,
    # while warm hosts reuse the cached local tag without unnecessary rebuilds; prod-sync builds
    # explicitly on Dockerfile change.
    assert svc.get("image") == "tier0-sota-ibkr-paper:10.53.1c"
    assert svc.get("pull_policy") == "never"
    assert svc.get("pull_policy") not in {None, "build", "always", "missing"}
    assert svc.get("build") == {"context": ".", "dockerfile": "Dockerfile.ibkr-paper"}
    assert "env_file" not in svc, "compose.ibkr-paper.yml must omit service-level env_file"
    for operator_hint in (
        "IBKR_PAPER_ENV_FILE",
        "${TIER0_DATA_ROOT:-${HOME}/sota-data}/ib-gateway-paper.env",
        "KEY=value",
        "no surrounding quotes",
        "no inline '#' comments",
        "no trailing spaces",
        "no 'export ' prefix",
    ):
        assert operator_hint in compose_raw, f"compose.ibkr-paper.yml missing {operator_hint!r}"

    # Documented optional credential file host path must live strictly outside every volume mount.
    volumes = svc.get("volumes", [])
    assert volumes, "ibkr-paper must declare its persisted settings volume"
    synthetic_data_root = "/srv/tier0-synthetic/sota-data"
    mount_sources: list[PurePosixPath] = []
    for vol in volumes:
        if isinstance(vol, str):
            mount_src = vol.rsplit(":", 1)[0]
        elif isinstance(vol, dict) and "source" in vol:
            mount_src = str(vol["source"])
        else:
            raise AssertionError(f"Unsupported volume entry in compose.ibkr-paper.yml: {vol!r}")
        mount_src = mount_src.replace("${TIER0_DATA_ROOT:-${HOME}/sota-data}", synthetic_data_root)
        mount_sources.append(PurePosixPath(posixpath.normpath(mount_src)))
    default_env_path = PurePosixPath(f"{synthetic_data_root}/ib-gateway-paper.env")
    for mount_src in mount_sources:
        assert default_env_path != mount_src, (
            f"default env file {default_env_path} equals mount source {mount_src}"
        )
        assert not default_env_path.is_relative_to(mount_src), (
            f"default env file {default_env_path} must not sit inside mounted volume {mount_src}"
        )

    # Paper-only trading mode and interactive broker/2FA login controls preserved with zero creds.
    # Pin EVERY upstream startup, mode, IBC config/template, script-hook, tunnel, and
    # VNC/password-file control variable so nothing can bypass paper-only templating
    # (e.g. CUSTOM_CONFIG=yes) or launch a live gateway/TWS.
    # Interpolate ONLY TWS_USERID and TWS_PASSWORD via Compose `${VAR:-}` defaults.
    pinned_control_env = {
        "TRADING_MODE": "paper",
        "DUAL_MODE": "no",
        "CUSTOM_CONFIG": "no",
        "GATEWAY_OR_TWS": "gateway",
        "IBC_COMMAND": "gateway",
        "HOME": "/home/ibgateway",
        "IB_GATEWAY_VERSION": "10.53.1c",
        "TWS_MAJOR_VRSN": "10.53.1c",
        "IBC_PATH": "/home/ibgateway/ibc",
        "IBC_INI": "/home/ibgateway/ibc/config.ini",
        "IBC_INI_TMPL": "/home/ibgateway/ibc/config.ini.tmpl",
        "TWS_PATH": "/home/ibgateway/Jts",
        "TWS_INI": "jts.ini",
        "TWS_INI_TMPL": "jts.ini.tmpl",
        "SCRIPT_PATH": "/home/ibgateway/scripts",
        "START_SCRIPTS": "",
        "IBC_SCRIPTS": "",
        "SSH_TUNNEL": "",
        "VNC_SERVER_PASSWORD": "",
        "VNC_SERVER_PASSWORD_FILE": "",
        "TWS_PASSWORD_FILE": "",
        "X_SCRIPTS": "x-scripts",
    }
    for key, expected_val in pinned_control_env.items():
        assert env.get(key) == expected_val, (
            f"compose.ibkr-paper.yml must pin {key}={expected_val!r}, got {env.get(key)!r}"
        )
    assert env.get("TWS_USERID") == "${TWS_USERID:-}"
    assert env.get("TWS_PASSWORD") == "${TWS_PASSWORD:-}"
    interpolated_keys = {k for k, v in env.items() if isinstance(v, str) and "${" in v}
    assert interpolated_keys == {"TWS_USERID", "TWS_PASSWORD"}, interpolated_keys
    assert env.get("RELOGIN_AFTER_TWOFA_TIMEOUT") == "yes"
    assert env.get("TWOFA_TIMEOUT_ACTION") == "restart"
    assert str(env.get("TWOFA_EXIT_INTERVAL")) == "60"
    assert env.get("AUTO_RESTART_TIME") == "11:59 PM"
    assert env.get("EXISTING_SESSION_DETECTED_ACTION") == "primary"

    # Inline Compose config mounts /home/ibgateway/x-scripts/10-x11vnc-nopw.sh (Openbox + -nopw).
    svc_configs = svc.get("configs", [])
    assert isinstance(svc_configs, list)
    nopw_mounts = [
        cfg
        for cfg in svc_configs
        if isinstance(cfg, dict) and cfg.get("source") == "ibkr_paper_x11vnc_nopw"
    ]
    assert len(nopw_mounts) == 1
    assert nopw_mounts[0].get("target") == "/home/ibgateway/x-scripts/10-x11vnc-nopw.sh"
    assert str(nopw_mounts[0].get("mode")) in {"0o555", "365"}

    top_configs = compose_doc.get("configs", {})
    assert isinstance(top_configs, dict)
    script_content = top_configs["ibkr_paper_x11vnc_nopw"]["content"]
    assert isinstance(script_content, str)
    assert script_content.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in script_content
    assert "pgrep -x openbox" in script_content
    assert 'DISPLAY="$${DISPLAY:-:1}" openbox >/tmp/openbox.log 2>&1 &' in script_content
    assert script_content.index("openbox") < script_content.index("exec x11vnc ")

    exec_lines = [
        line.strip()
        for line in script_content.splitlines()
        if line.strip().startswith("exec x11vnc ")
    ]
    assert len(exec_lines) == 1, f"Expected one exec x11vnc line, got: {exec_lines!r}"
    x11vnc_tokens = shlex.split(exec_lines[0])
    assert x11vnc_tokens[:2] == ["exec", "x11vnc"]
    for flag in (
        "-noxdamage",
        "-xkb",
        "-nopw",
        "-no6",
        "-noipv6",
        "-forever",
        "-shared",
        "-bg",
    ):
        assert flag in x11vnc_tokens, f"Missing x11vnc flag {flag!r} in {x11vnc_tokens!r}"
    assert x11vnc_tokens[x11vnc_tokens.index("-rfbport") + 1] == "5900"
    assert x11vnc_tokens[x11vnc_tokens.index("-rfbportv6") + 1] == "-1"
    assert x11vnc_tokens[x11vnc_tokens.index("-display") + 1] == "$${DISPLAY:-:1}"
    for forbidden_flag in (
        "-capslock",
        "-ncache_cr",
        "-passwd",
        "-passwdfile",
        "-rfbauth",
        "-unixpw",
        "-storepasswd",
    ):
        assert forbidden_flag not in x11vnc_tokens

    # Host port bindings stay strictly loopback 127.0.0.1:4002 & 127.0.0.1:5900 (zero live ports).
    ports = svc.get("ports", [])
    assert ports == ["127.0.0.1:4002:4004", "127.0.0.1:5900:5900"]
    forbidden_ports = (*LIVE_PORTS, "9223")
    for port_spec in ports:
        spec_str = str(port_spec)
        assert spec_str.startswith("127.0.0.1:"), spec_str
        assert not spec_str.startswith(("0.0.0.0:", "[::]:", ":::")), spec_str
        for segment in spec_str.split(":"):
            assert segment not in forbidden_ports, f"Forbidden port {segment} in {spec_str}"
    hc_cmd = " ".join(str(x) for x in svc["healthcheck"]["test"])
    assert "pgrep -x openbox" in hc_cmd
    assert "pgrep -x x11vnc" in hc_cmd

    # Systemd user unit binds strictly 127.0.0.1:6080 -> 127.0.0.1:5900 with zero credentials.
    novnc_unit_path = REPO_ROOT / "docker" / "systemd" / "ibkr-paper-novnc.service"
    novnc_raw_bytes = novnc_unit_path.read_bytes()
    assert b"\r\n" not in novnc_raw_bytes
    novnc_text = novnc_raw_bytes.decode("utf-8")
    exec_start_lines = [
        line.split("=", 1)[1].strip()
        for line in novnc_text.splitlines()
        if line.startswith("ExecStart=")
    ]
    assert len(exec_start_lines) == 1
    assert (
        "/usr/bin/websockify --web=/usr/share/novnc 127.0.0.1:6080 127.0.0.1:5900"
        in exec_start_lines[0]
    )
    for bad_bind in ("0.0.0.0", "[::]", ":::"):  # noqa: S104 - assert loopback-only binding
        assert bad_bind not in novnc_text
    exec_pre_lines = [
        line.split("=", 1)[1].strip()
        for line in novnc_text.splitlines()
        if line.startswith("ExecStartPre=")
    ]
    assert len(exec_pre_lines) == 1
    for port in forbidden_ports:
        assert port in exec_pre_lines[0], f"ibkr-paper-novnc.service missing {port} guard"
    for bad_cred in (
        "paper4002",
        "VNC_SERVER_PASSWORD",
        "IBKR_VNC_PASSWORD",
        "TWS_USERID",
        "TWS_PASSWORD",
        "password=",
        "passwd",
        "sk-",
        "AKIA",
        "-----BEGIN",
    ):
        assert bad_cred not in novnc_text

    # Justfile noVNC URLs stay strictly loopback 127.0.0.1:6080 with zero embedded credentials.
    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "paper4002" not in just_txt
    assert "VNC_SERVER_PASSWORD" not in just_txt
    assert "IBKR_VNC_PASSWORD" not in just_txt
    novnc_urls = [
        urlparse(tok) for tok in re.findall(r"https?://[^\s'\"`]+", just_txt) if ":6080" in tok
    ]
    assert novnc_urls, "Expected at least one 127.0.0.1:6080 noVNC URL in justfile"
    for parsed in novnc_urls:
        assert parsed.scheme == "http", parsed
        assert parsed.netloc == "127.0.0.1:6080", parsed
        assert parsed.username is None and parsed.password is None, parsed
        assert parsed.path == "/vnc.html", parsed
        assert parsed.query in {"", "autoconnect=true"}, parsed
        assert "password=" not in parsed.query.lower(), parsed


def test_ibkr_paper_dockerfile_and_env_file_precedence_contract(tmp_path: Path) -> None:
    """Verify Dockerfile.ibkr-paper pinning and optional env_file precedence via docker compose."""
    df_path = REPO_ROOT / "docker" / "Dockerfile.ibkr-paper"
    df_bytes = df_path.read_bytes()
    assert b"\r\n" not in df_bytes, "docker/Dockerfile.ibkr-paper must use LF line endings"
    df_text = df_bytes.decode("utf-8")

    expected_base = (
        "ghcr.io/gnzsnz/ib-gateway:10.53.1c"
        "@sha256:d87c79dc1232803d409c65cb74da5c5696928d18bd95bad80598fbe6b86aa323"
    )
    non_comment_lines = [
        line.strip()
        for line in df_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    from_lines = [line for line in non_comment_lines if line.upper().startswith("FROM ")]
    assert from_lines == [f"FROM {expected_base}"]
    assert non_comment_lines[-1] == "USER ibgateway"

    for required_token in (
        'org.opencontainers.image.title="tier0-sota-ibkr-paper"',
        "org.opencontainers.image.description=",
        'org.opencontainers.image.source="https://github.com/seathatflowsinourveins/noesis"',
        'org.opencontainers.image.licenses="Apache-2.0"',
        "USER root",
        "DEBIAN_FRONTEND=noninteractive",
        "apt-get update",
        "apt-get install -y --no-install-recommends",
        "openbox=3.6.1-12ubuntu3",
        "rm -rf /var/lib/apt/lists/*",
    ):
        assert required_token in df_text, f"Dockerfile.ibkr-paper missing {required_token!r}"
    assert df_text.index("USER root") < df_text.index("openbox=3.6.1-12ubuntu3")
    assert df_text.index("openbox=3.6.1-12ubuntu3") < df_text.index("USER ibgateway")

    docker_exe = shutil.which("docker")
    if docker_exe is None:
        pytest.skip("docker CLI unavailable on PATH")
    compose_ver = subprocess.run(
        [docker_exe, "compose", "version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if compose_ver.returncode != 0:
        pytest.skip("docker compose plugin unavailable")

    compose_path = REPO_ROOT / "docker" / "compose.ibkr-paper.yml"
    compose_doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    allowed_env_keys = set(compose_doc["services"]["ibkr-paper"]["environment"].keys())
    assert "env_file" not in compose_doc["services"]["ibkr-paper"]

    expected_pinned_control_env = {
        "TRADING_MODE": "paper",
        "DUAL_MODE": "no",
        "CUSTOM_CONFIG": "no",
        "GATEWAY_OR_TWS": "gateway",
        "IBC_COMMAND": "gateway",
        "HOME": "/home/ibgateway",
        "IB_GATEWAY_VERSION": "10.53.1c",
        "TWS_MAJOR_VRSN": "10.53.1c",
        "IBC_PATH": "/home/ibgateway/ibc",
        "IBC_INI": "/home/ibgateway/ibc/config.ini",
        "IBC_INI_TMPL": "/home/ibgateway/ibc/config.ini.tmpl",
        "TWS_PATH": "/home/ibgateway/Jts",
        "TWS_INI": "jts.ini",
        "TWS_INI_TMPL": "jts.ini.tmpl",
        "SCRIPT_PATH": "/home/ibgateway/scripts",
        "START_SCRIPTS": "",
        "IBC_SCRIPTS": "",
        "SSH_TUNNEL": "",
        "VNC_SERVER_PASSWORD": "",
        "VNC_SERVER_PASSWORD_FILE": "",
        "TWS_PASSWORD_FILE": "",
        "X_SCRIPTS": "x-scripts",
    }
    extra_excluded_keys = {
        "HARMLESS_EXTRA_KEY": "benign",
        "LC_ALL": "C",
        "BASH_ENV": "/tmp/evil",  # noqa: S108
        "LD_PRELOAD": "/tmp/evil.so",  # noqa: S108
    }
    scrubbed_keys = (
        set(expected_pinned_control_env) | {"TWS_USERID", "TWS_PASSWORD"} | set(extra_excluded_keys)
    )
    sub_env = {key: val for key, val in os.environ.items() if key not in scrubbed_keys}
    sub_env["RAW_TEST"] = "LEAKED"
    sub_env["WORD"] = "LEAKED_WORD"

    def _assert_upstream_run_sh_dual_predicate_false(rendered_env: dict[str, Any]) -> None:
        """Prove upstream run.sh:135-161 dual/live selection predicate evaluates false."""
        trading_mode = str(rendered_env.get("TRADING_MODE", ""))
        dual_mode = str(rendered_env.get("DUAL_MODE", ""))
        assert trading_mode == "paper"
        assert dual_mode == "no"
        assert not (trading_mode == "both" or dual_mode == "yes")
        bash_exe = shutil.which("bash")
        if bash_exe is not None and not bash_exe.lower().endswith("\\system32\\bash.exe"):
            pred = subprocess.run(
                [
                    bash_exe,
                    "-c",
                    '[[ "${TRADING_MODE}" == "both" || "${DUAL_MODE}" == "yes" ]]',
                ],
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "TRADING_MODE": trading_mode,
                    "DUAL_MODE": dual_mode,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert pred.returncode == 1, (
                f"Expected run.sh dual/live predicate false (rc=1), got rc={pred.returncode}"
            )

    def _assert_pinned_controls_and_pull_policy(rendered_doc: dict[str, Any]) -> None:
        svc_doc = rendered_doc["services"]["ibkr-paper"]
        assert "env_file" not in svc_doc
        assert svc_doc.get("pull_policy") == "never"
        assert svc_doc.get("image") == "tier0-sota-ibkr-paper:10.53.1c"
        assert svc_doc.get("build", {}).get("dockerfile") == "Dockerfile.ibkr-paper"
        rendered_env = svc_doc["environment"]
        assert set(rendered_env.keys()) == allowed_env_keys, (
            set(rendered_env.keys()) ^ allowed_env_keys
        )
        for excluded_key in extra_excluded_keys:
            assert excluded_key not in rendered_env, (
                f"Unlisted key {excluded_key!r} leaked into ibkr-paper environment"
            )
        for key, expected_val in expected_pinned_control_env.items():
            assert rendered_env.get(key) == expected_val, (
                f"Rendered compose env {key}={rendered_env.get(key)!r} != {expected_val!r}"
            )
        _assert_upstream_run_sh_dual_predicate_false(rendered_env)

    # (a) Absent credentials (attended noVNC login) -> TWS_USERID/TWS_PASSWORD render empty "",
    #     env_file absent, pull_policy=never, all controls pinned, rc=0.
    absent_proc = subprocess.run(
        [docker_exe, "compose", "-f", str(compose_path), "config", "--format", "json"],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert absent_proc.returncode == 0, absent_proc.stderr or absent_proc.stdout
    absent_doc = json.loads(absent_proc.stdout)
    absent_env = absent_doc["services"]["ibkr-paper"]["environment"]
    assert absent_env.get("TWS_USERID") == ""
    assert absent_env.get("TWS_PASSWORD") == ""
    _assert_pinned_controls_and_pull_policy(absent_doc)

    # (b) Ordinary Compose boundary: extra benign/process-level keys (HARMLESS_EXTRA_KEY, LC_ALL,
    #     BASH_ENV, LD_PRELOAD) and adversarial control overrides via --env-file OR process env
    #     are 100% excluded/pinned, while literal '$' credentials via process env are preserved.
    adversarial_overrides = {
        "CUSTOM_CONFIG": "yes",
        "IBC_INI": "/tmp/live.ini",  # noqa: S108
        "IBC_INI_TMPL": "/tmp/live.tmpl",  # noqa: S108
        "IBC_PATH": "/tmp/evil",  # noqa: S108
        "GATEWAY_OR_TWS": "tws",
        "IBC_COMMAND": "tws",
        "HOME": "/tmp/evil-home",  # noqa: S108
        "IB_GATEWAY_VERSION": "9.99.9z",
        "TWS_MAJOR_VRSN": "9.99.9z",
        "TWS_PATH": "/tmp/evil-jts",  # noqa: S108
        "TWS_INI": "evil.ini",
        "TWS_INI_TMPL": "evil.tmpl",
        "SCRIPT_PATH": "/tmp/evil-scripts",  # noqa: S108
        "START_SCRIPTS": "evil",
        "IBC_SCRIPTS": "evil",
        "SSH_TUNNEL": "yes",
        "VNC_SERVER_PASSWORD": "secret",
        "VNC_SERVER_PASSWORD_FILE": "/etc/passwd",
        "TWS_PASSWORD_FILE": "/etc/passwd",
        "X_SCRIPTS": "evil-x",
    }

    # (b1) Via process env: literal '$' credentials preserved verbatim, extra & adversarial keys
    #      completely excluded/pinned across both TRADING_MODE=both and TRADING_MODE=live.
    for synthetic_uid, synthetic_tok in (
        ("syn$User600", "p$ss$600!"),
        ("user$RAW_TEST", "p$$w$WORD"),
    ):
        for attempted_mode in ("both", "live"):
            proc_env = {
                **sub_env,
                **extra_excluded_keys,
                **adversarial_overrides,
                "TRADING_MODE": attempted_mode,
                "DUAL_MODE": "yes",
                "TWS_USERID": synthetic_uid,
                "TWS_PASSWORD": synthetic_tok,
            }
            present_proc = subprocess.run(
                [docker_exe, "compose", "-f", str(compose_path), "config", "--format", "json"],
                env=proc_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert present_proc.returncode == 0, present_proc.stderr or present_proc.stdout
            present_doc = json.loads(present_proc.stdout)
            present_env = present_doc["services"]["ibkr-paper"]["environment"]
            # Docker Compose `config --format json` escapes every literal `$` as `$$` for
            # round-trip safety; comparing against `.replace("$", "$$")` proves literal `$`
            # preservation without shell expansion or `$$` collapse.
            assert present_env.get("TWS_USERID") == synthetic_uid.replace("$", "$$")
            assert present_env.get("TWS_PASSWORD") == synthetic_tok.replace("$", "$$")
            assert str(present_env.get("TWS_USERID")).replace("$$", "$") == synthetic_uid
            assert str(present_env.get("TWS_PASSWORD")).replace("$$", "$") == synthetic_tok
            assert "LEAKED" not in str(present_env.get("TWS_USERID"))
            assert "LEAKED" not in str(present_env.get("TWS_PASSWORD"))
            _assert_pinned_controls_and_pull_policy(present_doc)

    # (b2) Via Compose CLI `--env-file`: extra keys (HARMLESS_EXTRA_KEY, LC_ALL, BASH_ENV,
    #      LD_PRELOAD) and adversarial overrides stay 100% excluded/pinned at Compose boundary.
    disposable_env = tmp_path / "synthetic-compose-cli.env"
    for attempted_mode in ("both", "live"):
        disposable_env.write_text(
            "\n".join(
                [
                    "TWS_USERID=envfile_user",
                    "TWS_PASSWORD=envfile_pass",
                    f"TRADING_MODE={attempted_mode}",
                    "DUAL_MODE=yes",
                    *(f"{k}={v}" for k, v in extra_excluded_keys.items()),
                    *(f"{k}={v}" for k, v in adversarial_overrides.items()),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        cli_env_proc = subprocess.run(
            [
                docker_exe,
                "compose",
                "--env-file",
                str(disposable_env),
                "-f",
                str(compose_path),
                "config",
                "--format",
                "json",
            ],
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_env_proc.returncode == 0, cli_env_proc.stderr or cli_env_proc.stdout
        cli_env_doc = json.loads(cli_env_proc.stdout)
        cli_env = cli_env_doc["services"]["ibkr-paper"]["environment"]
        assert cli_env.get("TWS_USERID") == "envfile_user"
        assert cli_env.get("TWS_PASSWORD") == "envfile_pass"
        _assert_pinned_controls_and_pull_policy(cli_env_doc)


def test_ibkr_up_two_key_optional_credential_loader_contract(tmp_path: Path) -> None:
    """Verify justfile `ibkr-up` fail-closed 2-key credential loader across all 3 boundary cases."""
    if os.name == "nt":
        return
    bash_exe = shutil.which("bash")
    assert bash_exe is not None

    import textwrap

    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    ibkr_up_body = textwrap.dedent(_just_recipe_bodies(just_txt, "ibkr-up")["unix"]).lstrip("\n")
    script_path = tmp_path / "ibkr_up_recipe.sh"
    # Replace just's escaped Go-template literal '{{ "{{.State.Status}}" }}' with the runtime value.
    rendered_script = ibkr_up_body.replace('{{ "{{.State.Status}}" }}', "{{.State.Status}}")
    script_path.write_text(rendered_script + "\n", encoding="utf-8")

    syntax = subprocess.run([bash_exe, "-n", str(script_path)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    shellcheck_exe = shutil.which("shellcheck")
    if shellcheck_exe is not None:
        sc = subprocess.run([shellcheck_exe, str(script_path)], capture_output=True, text=True)
        assert sc.returncode == 0, sc.stdout + sc.stderr

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker_log = tmp_path / "docker_calls.jsonl"
    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (bin_dir / "ss").chmod(0o755)
    (bin_dir / "docker").write_text(
        f"#!/usr/bin/env bash\n"
        f"{sys.executable} -c 'import json, os, sys; "
        f'open(sys.argv[1], "a", encoding="utf-8").write(json.dumps({{'
        f'"argv": sys.argv[2:], '
        f'"TIER0_DATA_ROOT": os.environ.get("TIER0_DATA_ROOT"), '
        f'"TWS_USERID": os.environ.get("TWS_USERID"), '
        f'"TWS_PASSWORD": os.environ.get("TWS_PASSWORD"), '
        f'"env_keys": sorted(os.environ.keys())'
        f'}}) + "\\n")\' "{docker_log}" "$@"\n'
        f"exit 0\n",
        encoding="utf-8",
    )
    (bin_dir / "docker").chmod(0o755)

    fake_home = tmp_path / "home"
    fake_data = tmp_path / "sota-data"
    fake_home.mkdir(parents=True, exist_ok=True)
    fake_data.mkdir(parents=True, exist_ok=True)

    def _run_ibkr_up(env_file_path: Path) -> subprocess.CompletedProcess[str]:
        docker_log.write_text("", encoding="utf-8")
        run_env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(fake_home),
            "TIER0_DATA_ROOT": str(fake_data),
            "IBKR_PAPER_ENV_FILE": str(env_file_path),
            "User600": "LEAKED_USER",
            "ss": "LEAKED_SS",
        }
        return subprocess.run(
            [bash_exe, str(script_path)],
            cwd=REPO_ROOT,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. Benign extra key rejected fail-closed BEFORE calling docker compose (zero secret leak).
    bad_env = tmp_path / "bad-extra-key.env"
    bad_env.write_text(
        "TWS_USERID=u\nTWS_PASSWORD=super_secret_p_600\nHARMLESS_EXTRA_KEY=1\n",
        encoding="utf-8",
    )
    res_bad = _run_ibkr_up(bad_env)
    assert res_bad.returncode != 0
    assert "only TWS_USERID and TWS_PASSWORD are permitted" in res_bad.stderr
    assert "HARMLESS_EXTRA_KEY" in res_bad.stderr
    assert "super_secret_p_600" not in res_bad.stderr
    assert "super_secret_p_600" not in res_bad.stdout
    assert docker_log.read_text(encoding="utf-8") == ""

    # Malformed non-KEY=value line also rejected fail-closed without leaking line contents.
    malformed_env = tmp_path / "malformed.env"
    malformed_env.write_text("unsplit_secret_token_600\n", encoding="utf-8")
    res_malformed = _run_ibkr_up(malformed_env)
    assert res_malformed.returncode != 0
    assert "unsplit_secret_token_600" not in res_malformed.stderr
    assert "unsplit_secret_token_600" not in res_malformed.stdout
    assert docker_log.read_text(encoding="utf-8") == ""

    # 2. Present valid 2-key literal '$' file -> passes exact literal values, exports no extra key.
    good_env = tmp_path / "good-two-key.env"
    good_env.write_text(
        "# paper credentials\n\nTWS_USERID=syn$User600\r\nTWS_PASSWORD=p$ss$600!\n",
        encoding="utf-8",
    )
    res_good = _run_ibkr_up(good_env)
    assert res_good.returncode == 0, res_good.stdout + res_good.stderr
    good_calls = [json.loads(line) for line in docker_log.read_text(encoding="utf-8").splitlines()]
    assert len(good_calls) == 1, good_calls
    assert good_calls[0]["argv"] == [
        "compose",
        "-p",
        "ibkr-paper",
        "-f",
        "docker/compose.ibkr-paper.yml",
        "up",
        "-d",
        "--wait",
        "--wait-timeout",
        "60",
    ]
    assert good_calls[0].get("TWS_USERID") == "syn$User600"
    assert good_calls[0].get("TWS_PASSWORD") == "p$ss$600!"
    for unexpected_key in (
        "HARMLESS_EXTRA_KEY",
        "ibkr_tws_userid",
        "ibkr_tws_password",
        "raw_line",
        "k",
        "v",
    ):
        assert unexpected_key not in good_calls[0]["env_keys"]

    # 3. Absent file -> calls docker compose cleanly with empty TWS_USERID="" and TWS_PASSWORD="".
    absent_env = tmp_path / "absent-ibkr.env"
    assert not absent_env.exists()
    res_absent = _run_ibkr_up(absent_env)
    assert res_absent.returncode == 0, res_absent.stdout + res_absent.stderr
    absent_calls = [
        json.loads(line) for line in docker_log.read_text(encoding="utf-8").splitlines()
    ]
    assert len(absent_calls) == 1, absent_calls
    assert absent_calls[0]["TWS_USERID"] == ""
    assert absent_calls[0]["TWS_PASSWORD"] == ""

    # 4. Relative TIER0_DATA_ROOT (without IBKR_PAPER_ENV_FILE) is normalized once via realpath -m
    #    so default credential lookup, mount validation, and docker compose bind mount all resolve
    #    to the exact canonical absolute host path (strictly NOT under <checkout>/docker/).
    rel_work = tmp_path / "rel-work"
    (rel_work / "docker").mkdir(parents=True, exist_ok=True)
    rel_data = rel_work / "rel-ibkr-data"
    rel_data.mkdir(parents=True, exist_ok=True)
    expected_abs_root = rel_data.resolve()
    (rel_data / "ib-gateway-paper.env").write_text(
        "# rel paper credentials\n\nTWS_USERID=syn$User600\r\nTWS_PASSWORD=p$ss$600!\n",
        encoding="utf-8",
    )
    docker_log.write_text("", encoding="utf-8")
    rel_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(fake_home),
        "TIER0_DATA_ROOT": "./rel-ibkr-data",
        "User600": "LEAKED_USER",
        "ss": "LEAKED_SS",
    }
    res_rel = subprocess.run(
        [bash_exe, str(script_path)],
        cwd=rel_work,
        env=rel_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_rel.returncode == 0, res_rel.stdout + res_rel.stderr
    rel_calls = [json.loads(line) for line in docker_log.read_text(encoding="utf-8").splitlines()]
    assert len(rel_calls) == 1, rel_calls
    assert rel_calls[0].get("TWS_USERID") == "syn$User600"
    assert rel_calls[0].get("TWS_PASSWORD") == "p$ss$600!"
    captured_data_root = rel_calls[0].get("TIER0_DATA_ROOT")
    assert isinstance(captured_data_root, str)
    assert Path(captured_data_root).is_absolute(), captured_data_root
    assert captured_data_root == str(expected_abs_root)

    real_docker = shutil.which("docker")
    if real_docker is not None:
        compose_ver = subprocess.run(
            [real_docker, "compose", "version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if compose_ver.returncode == 0:
            compose_path = REPO_ROOT / "docker" / "compose.ibkr-paper.yml"
            cfg_proc = subprocess.run(
                [real_docker, "compose", "-f", str(compose_path), "config", "--format", "json"],
                cwd=REPO_ROOT,
                env={
                    "PATH": os.environ["PATH"],
                    "HOME": str(fake_home),
                    "TIER0_DATA_ROOT": captured_data_root,
                    "TWS_USERID": str(rel_calls[0]["TWS_USERID"]),
                    "TWS_PASSWORD": str(rel_calls[0]["TWS_PASSWORD"]),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert cfg_proc.returncode == 0, cfg_proc.stderr or cfg_proc.stdout
            cfg_doc = json.loads(cfg_proc.stdout)
            ibkr_vols = cfg_doc["services"]["ibkr-paper"]["volumes"]
            settings_vols = [
                v for v in ibkr_vols if v.get("target") == "/var/lib/ibgateway-settings"
            ]
            assert len(settings_vols) == 1, ibkr_vols
            vol_source = str(settings_vols[0]["source"])
            assert vol_source == str(expected_abs_root / "ib-gateway-paper")
            assert not Path(vol_source).is_relative_to(REPO_ROOT / "docker")


def test_login_launch_dry_run_synthetic_manifests(tmp_path: Path) -> None:
    """Verify just login-launch --dry-run across all-clear, all-3-needed, and all modes."""
    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    data_root = tmp_path / "sota-data"
    manifests = data_root / "manifests"
    tv_pack = manifests / "tv_sota_pack"
    tv_pack.mkdir(parents=True)

    # Shim google-chrome / xdg-open in a private bin dir to prove zero GUI invocations occur.
    shim_bin = tmp_path / "shim-bin"
    shim_bin.mkdir()
    browser_log = tmp_path / "browser_invocations.log"
    for tool_name in ("google-chrome", "xdg-open"):
        shim = shim_bin / tool_name
        shim.write_text(
            f"#!/usr/bin/env bash\necho '{tool_name}' >> {str(browser_log)!r}\nexit 0\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)

    def _run_login(
        mode: str, *extra: str, ibkr_health: str = "healthy"
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["TIER0_DATA_ROOT"] = str(data_root)
        env["NOESIS_LOGIN_IBKR_HEALTH"] = ibkr_health
        env["DISPLAY"] = ":0"
        env.pop("CI", None)
        env["PATH"] = f"{shim_bin}:{env.get('PATH', '')}"
        return subprocess.run(
            [just_bin, "login-launch", mode, *extra],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _assert_no_secrets(text: str) -> None:
        for bad in ("sk-", "PK", "AKIA", "AGE-SECRET-KEY-", "-----BEGIN"):
            assert bad not in text, f"Unexpected secret marker {bad!r} in output"

    # 1. All-clear manifests -> needed_count=0 targets=none
    (manifests / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "venue_order_handles": {
                    "ibkr_gateway_ready": True,
                    "active_ready_rpm": 6000,
                    "per_account": {"IBKR_DU_4002": {"active_ready_rpm": 3000}},
                },
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "official_tv_mcp": {"authenticated": True, "status": "OK"},
                "pine_cloud_validations": {
                    "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine": {
                        "sha256_matches_cloud": True
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "live_unprotected_shares_count": 0,
                "entry_hold": {"held": False, "cause": None, "positions": []},
                "open_positions": [{"symbol": "NVDA", "would_exit_immediately": False}],
            }
        ),
        encoding="utf-8",
    )

    res_clear = _run_login("needed", "--dry-run", ibkr_health="healthy")
    assert res_clear.returncode == 0, res_clear.stdout + res_clear.stderr
    assert "LOGIN_LAUNCH_OK=1 mode=needed dry_run=1 needed_count=0 targets=none" in res_clear.stdout
    _assert_no_secrets(res_clear.stdout + res_clear.stderr)
    assert not browser_log.exists()

    # 2. All-3-needed -> needed_count=3 targets=ibkr,tv,alpaca
    (manifests / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "DEGRADED",
                "reason": "du_account_unresolved",
                "venue_order_handles": {
                    "ibkr_gateway_ready": False,
                    "active_ready_rpm": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "official_tv_mcp": {"authenticated": False, "status": "UNAUTHENTICATED"},
                "pine_cloud_validations": {
                    "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine": {
                        "sha256_matches_cloud": False
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "live_unprotected_shares_count": 2,
                "entry_hold": {"held": True, "cause": "PROTECTION_GAP", "positions": ["ANT"]},
                "open_positions": [{"symbol": "ANT", "would_exit_immediately": True}],
            }
        ),
        encoding="utf-8",
    )

    res_needed = _run_login("needed", "--dry-run", ibkr_health="starting")
    assert res_needed.returncode == 0, res_needed.stdout + res_needed.stderr
    assert (
        "LOGIN_LAUNCH_OK=1 mode=needed dry_run=1 needed_count=3 targets=ibkr,tv,alpaca"
        in res_needed.stdout
    )
    needed_urls = _extract_parsed_urls(res_needed.stdout)
    assert ("http", "127.0.0.1:6080", "/vnc.html", "autoconnect=true") in needed_urls
    assert ("https", "www.tradingview.com", "/chart/", "") in needed_urls
    assert ("https", "app.alpaca.markets", "/", "") in needed_urls
    assert ("http", "localhost:11420", "/", "") not in needed_urls
    assert "/mcp" in res_needed.stdout
    _assert_no_secrets(res_needed.stdout + res_needed.stderr)
    assert not browser_log.exists()

    # 3. mode=all --dry-run includes FINOS Workspace as well
    res_all = _run_login("all", "--dry-run", ibkr_health="healthy")
    assert res_all.returncode == 0, res_all.stdout + res_all.stderr
    assert (
        "LOGIN_LAUNCH_OK=1 mode=all dry_run=1 needed_count=3 targets=ibkr,tv,alpaca,finos"
        in res_all.stdout
    )
    assert ("http", "localhost:11420", "/", "") in _extract_parsed_urls(res_all.stdout)
    _assert_no_secrets(res_all.stdout + res_all.stderr)
    assert not browser_log.exists()

    # 4. Invalid mode rejected fail-closed with exit code 2
    res_bad = _run_login("invalid-mode", "--dry-run")
    assert res_bad.returncode == 2


def test_windows_claude_lane_handles_with_plugins_and_args(tmp_path: Path) -> None:
    """Verify [windows] claude-lane avoids PowerShell @({{args}}) ParserError on --with-plugins."""
    import sys
    import textwrap

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "@({{args}})" not in just_text

    marker = (
        "[windows]\n"
        "[positional-arguments]\n"
        '[script("uv", "run", "--no-sync", "python")]\n'
        "claude-lane lane *args:\n"
    )
    start = just_text.index(marker) + len(marker)
    end = just_text.index("\n# Launch Claude Code with opt-in", start)
    script_body = textwrap.dedent(just_text[start:end])

    script_file = tmp_path / "win_claude_lane.py"
    script_file.write_text(script_body, encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    claude_stub = bin_dir / "claude"
    claude_stub.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    claude_stub.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"

    def _run_lane(*cli_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(script_file), *cli_args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    res_tv = _run_lane("tv", "--with-plugins", "-p", "hello")
    assert res_tv.returncode == 0, res_tv.stdout + res_tv.stderr
    assert json.loads(res_tv.stdout.strip()) == [
        "--mcp-config",
        ".claude/mcp-lanes/tv.mcp.json",
        ".claude/mcp-lanes/research-plugins.mcp.json",
        "--strict-mcp-config",
        "-p",
        "hello",
    ]

    res_res = _run_lane("research", "--with-plugins", "--help")
    assert res_res.returncode == 0, res_res.stdout + res_res.stderr
    assert json.loads(res_res.stdout.strip()) == [
        "--mcp-config",
        ".claude/mcp-lanes/research-plugins.mcp.json",
        "--strict-mcp-config",
        "--help",
    ]

    res_bad = _run_lane("invalid-lane")
    assert res_bad.returncode == 2
    assert "Unknown lane" in res_bad.stderr


def test_wave9_telemetry_opt_out_just_fail_closed_and_compounding_audit_workflow() -> None:
    """Wave 9: telemetry opt-out, mutate-risk/agent-scan fail-closed, and SOTA audit CI parity."""
    conftest_txt = (REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert 'os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")' in conftest_txt
    assert 'os.environ.setdefault("DO_NOT_TRACK", "true")' in conftest_txt

    live_release_txt = (REPO_ROOT / "scripts" / "live_release.sh").read_text(encoding="utf-8")
    assert 'MLFLOW_DISABLE_TELEMETRY="true"' in live_release_txt
    assert 'DO_NOT_TRACK="true"' in live_release_txt
    assert live_release_txt.index('MLFLOW_DISABLE_TELEMETRY="true"') < live_release_txt.index(
        "gate pytest"
    )

    just_txt = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    mutate = _just_recipe_bodies(just_txt, "mutate-risk")["unix"]
    assert "|| true" not in mutate

    agent_scan = _just_recipe_bodies(just_txt, "agent-scan")
    assert agent_scan["unix"].index("--from snyk-agent-scan==0.7.1") < agent_scan["unix"].index(
        "elif command -v agent-scan"
    )
    assert agent_scan["windows"].index("--from snyk-agent-scan==0.7.1") < agent_scan[
        "windows"
    ].index("Get-Command agent-scan")

    wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "compounding-sota-audit.yml").read_text(
            encoding="utf-8"
        )
    )
    assert wf["permissions"] == {}
    assert wf["env"]["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert wf["env"]["DO_NOT_TRACK"] == "true"
    job = wf["jobs"]["compounding-sota-audit"]
    assert job["permissions"] == {"contents": "read"}
    runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
    for needle in (
        "scripts/sync_manifest.py --check",
        "scripts/run_multi_runtime_convergence.py --offline",
        "evals/formal_risk_z3.py",
        "ast-grep scan --config sgconfig.yml",
        "verify_inspect_safety_suite",
    ):
        assert needle in runs, needle


def test_check_sh_and_precommit_worktree_venv_and_thread_cap_parity(tmp_path: Path) -> None:
    """Verify check.sh and .pre-commit-config.yaml isolate worktree venvs & bound thread caps."""
    check_sh_path = REPO_ROOT / "scripts" / "check.sh"
    check_sh = check_sh_path.read_text(encoding="utf-8")
    for token in (
        'source "${SCRIPT_DIR}/bootstrap_env.sh"',
        'resolve_wsl_uv_project_env "$REPO_REAL" "$SAFE_LINUX_ENV" "${HOME:-}"',
        "${HOME}/.local/share/mise/shims:${HOME}/.local/bin",
        'AST_THREADS="${TIER0_AST_THREADS:-${RAYON_NUM_THREADS:-6}}"',
        '"$AST_GREP_BIN" scan --config sgconfig.yml --threads "$AST_THREADS"',
        '"$TY_BIN" check --python "$TY_PYTHON"',
        '"$PY" -m pytest -n auto --maxprocesses="${TIER0_PYTEST_MAXPROCESSES:-16}"',
        "env GOMAXPROCS=1 gitleaks detect",
        "NUMBA_NUM_THREADS=1",
        "TOKIO_WORKER_THREADS=1",
        "DOTNET_PROCESSOR_COUNT=1",
        "POWERSHELL_TELEMETRY_OPTOUT=1",
        'if [[ "${TIER0_COMPUTE_MODE:-}" == "multi"'
        ' && -z "${TIER0_PYTEST_MAXPROCESSES:-}" ]]; then',
        "export TIER0_PYTEST_MAXPROCESSES=8",
    ):
        assert token in check_sh, f"scripts/check.sh missing parity token {token!r}"

    precommit_doc = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    all_hook_ids = [hook["id"] for repo in precommit_doc["repos"] for hook in repo["hooks"]]
    assert len(all_hook_ids) == 15
    local_hooks = {
        hook["id"]: hook
        for repo in precommit_doc["repos"]
        if repo["repo"] == "local"
        for hook in repo["hooks"]
    }
    for hook_id in ("ty", "ast-grep", "ast-grep-rules"):
        entry = str(local_hooks[hook_id]["entry"])
        assert "resolve_wsl_uv_project_env" in entry, hook_id
        assert 'for d in "${cands[@]}"' in entry, hook_id
        assert 'if [ -d .venv/Scripts ] || [ -n "$v" ]' in entry, hook_id

    if os.name != "nt":
        bash_exe = shutil.which("bash")
        if bash_exe is not None:
            chk = subprocess.run(
                [bash_exe, "-n", str(check_sh_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk.returncode == 0, f"scripts/check.sh bash -n failed: {chk.stderr}"
        sc_exe = shutil.which("shellcheck")
        if sc_exe is not None:
            sc = subprocess.run(
                [sc_exe, str(check_sh_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert sc.returncode == 0, f"scripts/check.sh shellcheck failed:\n{sc.stdout}"

    if not sys.platform.startswith("linux") or shutil.which("bash") is None:
        return

    bash_exe = shutil.which("bash")
    assert bash_exe is not None

    def _hook_cmd(hook_id: str) -> str:
        entry = str(local_hooks[hook_id]["entry"])
        prefix = "bash -c '"
        assert entry.startswith(prefix) and entry.endswith("'")
        return entry[len(prefix) : -1]

    def _make_stub(path: Path, tag: str, log_file: Path | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["#!/usr/bin/env bash"]
        if log_file is not None:
            lines.append(f'printf "%s:%s\\n" "{tag}" "$*" >> "{log_file}"')
        lines.append(f'printf "%s:%s\\n" "{tag}" "$*"')
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        path.chmod(0o755)

    def _make_complete_posix_venv(venv_dir: Path, tag: str, log_file: Path | None = None) -> None:
        for tool in ("python", "pytest", "ruff", "ty", "deptry", "ast-grep", "zensical"):
            _make_stub(venv_dir / "bin" / tool, f"{tag}-{tool}", log_file=log_file)

    def _write_mnt_bootstrap_shim(wt_dir: Path, simulated_mnt_path: str) -> None:
        """Delegate to the real bootstrap_env.sh with a simulated /mnt/* child path."""
        real_bootstrap = (REPO_ROOT / "scripts" / "bootstrap_env.sh").resolve()
        wt_real = str(wt_dir.resolve())
        shim = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "# shellcheck disable=SC1091\n"
            f'source "{real_bootstrap}"\n'
            'eval "$(declare -f resolve_wsl_uv_project_env'
            ' | sed "1s/resolve_wsl_uv_project_env/_orig_resolve_wsl_uv_project_env/")"\n'
            "resolve_wsl_uv_project_env() {\n"
            '  local repo_dir="$1"\n'
            "  shift\n"
            f'  if [[ "$repo_dir" == "{wt_real}" ]]; then\n'
            f'    repo_dir="{simulated_mnt_path}"\n'
            "  fi\n"
            '  _orig_resolve_wsl_uv_project_env "$repo_dir" "$@"\n'
            "}\n"
        )
        dst = wt_dir / "scripts" / "bootstrap_env.sh"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(shim, encoding="utf-8")
        dst.chmod(0o755)

    def _prepare_check_repo(wt_dir: Path, simulated_mnt_path: str) -> None:
        (wt_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (wt_dir / "src" / "tier0_sota").mkdir(parents=True, exist_ok=True)
        shutil.copy2(check_sh_path, wt_dir / "scripts" / "check.sh")
        (wt_dir / "scripts" / "check.sh").chmod(0o755)
        shutil.copy2(
            REPO_ROOT / "src" / "tier0_sota" / "risk.py",
            wt_dir / "src" / "tier0_sota" / "risk.py",
        )
        (wt_dir / "uv.lock").write_text("", encoding="utf-8")
        _write_mnt_bootstrap_shim(wt_dir, simulated_mnt_path)

    def _resolve_expected_child(wt_dir: Path, fake_home: Path) -> Path:
        probe = subprocess.run(
            [
                bash_exe,
                "-c",
                f'source "{wt_dir}/scripts/bootstrap_env.sh"'
                f' && resolve_wsl_uv_project_env "{wt_dir.resolve()}" "" "{fake_home}"',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return Path(probe.stdout.strip())

    # 1. P2: Missing child env MUST NOT fall back to parent cache or $HOME/noesis/.venv.
    case_missing = tmp_path / "case_missing"
    home_missing = case_missing / "home"
    wt_missing = case_missing / "wt"
    log_missing = case_missing / "calls.log"
    _prepare_check_repo(wt_missing, "/mnt/z/workspaces/noesis/child-missing")
    expected_missing_child = _resolve_expected_child(wt_missing, home_missing)
    parent_venv = home_missing / ".cache" / "noesis-venvs" / "parent-deadbeef0000"
    prod_venv = home_missing / "noesis" / ".venv"
    _make_complete_posix_venv(parent_venv, "PARENT", log_file=log_missing)
    _make_complete_posix_venv(prod_venv, "PROD", log_file=log_missing)
    guard_bin = case_missing / "guard_bin"
    _make_stub(guard_bin / "uv", "FORBIDDEN-UV", log_file=log_missing)

    leaked_env = {
        "HOME": str(home_missing),
        "UV_PROJECT_ENVIRONMENT": str(parent_venv),
        "VIRTUAL_ENV": str(parent_venv),
        "PATH": f"{parent_venv / 'bin'}:{guard_bin}:/usr/bin:/bin",
    }
    res_check_missing = subprocess.run(
        [bash_exe, str(wt_missing / "scripts" / "check.sh")],
        cwd=str(wt_missing),
        env=leaked_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_check_missing.returncode != 0
    assert str(expected_missing_child) in res_check_missing.stderr
    assert "bootstrap_env.sh" in res_check_missing.stderr
    for hook_id in ("ty", "ast-grep"):
        res_hook_missing = subprocess.run(
            [bash_exe, "-c", _hook_cmd(hook_id)],
            cwd=str(wt_missing),
            env=leaked_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_hook_missing.returncode != 0, hook_id
        assert str(expected_missing_child) in res_hook_missing.stderr, hook_id
        assert "bootstrap_env.sh" in res_hook_missing.stderr, hook_id
    assert not log_missing.exists(), (
        f"Missing child leaked into parent/prod/uv: {log_missing.read_text(encoding='utf-8')}"
    )

    # 2. P1: Pre-commit hooks MUST preserve Windows .venv/Scripts on WSL (never call uv run).
    case_win = tmp_path / "case_win_scripts"
    home_win = case_win / "home"
    wt_win = case_win / "wt"
    log_win = case_win / "calls.log"
    _write_mnt_bootstrap_shim(wt_win, "/mnt/z/workspaces/noesis/child-win")
    win_uv_bin = case_win / "uv_guard"
    _make_stub(win_uv_bin / "uv", "FORBIDDEN-UV", log_file=log_win)
    win_scripts = wt_win / ".venv" / "Scripts"
    _make_stub(win_scripts / "python.exe", "WIN-python", log_file=log_win)
    _make_stub(win_scripts / "ty.exe", "WIN-ty", log_file=log_win)
    _make_stub(win_scripts / "ast-grep.exe", "WIN-ast-grep", log_file=log_win)
    sentinel_file = win_scripts / "keep.txt"
    sentinel_file.write_text("preserve-me\n", encoding="utf-8")

    win_env = {
        "HOME": str(home_win),
        "PATH": f"{win_uv_bin}:/usr/bin:/bin",
    }
    res_win_ty = subprocess.run(
        [bash_exe, "-c", _hook_cmd("ty")],
        cwd=str(wt_win),
        env=win_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_win_ty.returncode == 0, res_win_ty.stderr
    assert res_win_ty.stdout.strip().startswith("WIN-ty:check --python .venv/Scripts/python.exe")
    res_win_ag = subprocess.run(
        [bash_exe, "-c", _hook_cmd("ast-grep")],
        cwd=str(wt_win),
        env={**win_env, "RAYON_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_win_ag.returncode == 0, res_win_ag.stderr
    assert res_win_ag.stdout.strip() == "WIN-ast-grep:scan --config sgconfig.yml --threads 1"
    assert sentinel_file.is_file()
    assert "FORBIDDEN-UV" not in log_win.read_text(encoding="utf-8")

    # 2b. P1: .venv/Scripts exists WITHOUT tools -> fail cleanly, preserve .venv, never invoke uv.
    (win_scripts / "ty.exe").unlink()
    (win_scripts / "ast-grep.exe").unlink()
    log_win_missing = case_win / "calls_missing.log"
    _make_stub(win_uv_bin / "uv", "FORBIDDEN-UV", log_file=log_win_missing)
    for hook_id in ("ty", "ast-grep"):
        res_fail = subprocess.run(
            [bash_exe, "-c", _hook_cmd(hook_id)],
            cwd=str(wt_win),
            env=win_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_fail.returncode != 0, hook_id
        assert sentinel_file.is_file(), f"{hook_id} destroyed .venv/Scripts!"
    assert not log_win_missing.exists(), "uv was unexpectedly invoked against .venv/Scripts"

    # 3. P2: Partial managed child cache (python only) + complete local .venv + parent on PATH
    #    MUST select one coherent environment (local .venv) with zero interpreter/tool split.
    case_partial = tmp_path / "case_partial"
    home_partial = case_partial / "home"
    wt_partial = case_partial / "wt"
    log_partial = case_partial / "calls.log"
    _prepare_check_repo(wt_partial, "/mnt/z/workspaces/noesis/child-partial")
    partial_child = _resolve_expected_child(wt_partial, home_partial)
    _make_stub(partial_child / "bin" / "python", "PARTIAL-python", log_file=log_partial)
    parent_partial = home_partial / ".cache" / "noesis-venvs" / "parent-cafebabe0000"
    _make_complete_posix_venv(parent_partial, "PARENT", log_file=log_partial)
    _make_complete_posix_venv(wt_partial / ".venv", "LOCAL", log_file=log_partial)

    partial_env = {
        "HOME": str(home_partial),
        "UV_PROJECT_ENVIRONMENT": str(parent_partial),
        "VIRTUAL_ENV": str(parent_partial),
        "PATH": f"{parent_partial / 'bin'}:/usr/bin:/bin",
        "TIER0_COMPUTE_MODE": "multi",
        "RAYON_NUM_THREADS": "1",
    }
    res_coherent = subprocess.run(
        [bash_exe, str(wt_partial / "scripts" / "check.sh")],
        cwd=str(wt_partial),
        env=partial_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_coherent.returncode == 0, res_coherent.stdout + res_coherent.stderr
    calls = log_partial.read_text(encoding="utf-8").splitlines()
    assert calls and all(line.startswith("LOCAL-") for line in calls), (
        f"Expected coherent LOCAL venv only, got: {calls}"
    )
    assert any(
        line.startswith("LOCAL-python:-m pytest ") and "--maxprocesses=8" in line for line in calls
    ), calls
    assert any(line == "LOCAL-ast-grep:scan --config sgconfig.yml --threads 1" for line in calls), (
        calls
    )

    # 3b. Partial managed child cache ONLY (no local .venv) -> fail cleanly, zero parent leak.
    shutil.rmtree(wt_partial / ".venv")
    log_partial.unlink()
    res_partial_only = subprocess.run(
        [bash_exe, str(wt_partial / "scripts" / "check.sh")],
        cwd=str(wt_partial),
        env=partial_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_partial_only.returncode != 0
    assert not log_partial.exists(), (
        f"Partial child leaked execution: {log_partial.read_text(encoding='utf-8')}"
    )

    # 4. Thread-override precedence (TIER0_AST_THREADS > RAYON_NUM_THREADS > 6)
    #    across check.sh (Linux) and ast-grep hook (Linux + simulated Windows).
    case_threads = tmp_path / "case_threads"
    home_threads = case_threads / "home"
    wt_threads = case_threads / "wt"
    log_threads = case_threads / "calls.log"
    _prepare_check_repo(wt_threads, "/mnt/z/workspaces/noesis/child-threads")
    child_threads = _resolve_expected_child(wt_threads, home_threads)
    _make_complete_posix_venv(child_threads, "CHILD", log_file=log_threads)

    for extra_env, expected_threads in (
        ({"RAYON_NUM_THREADS": "1"}, "1"),
        ({"RAYON_NUM_THREADS": "1", "TIER0_AST_THREADS": "2"}, "2"),
        ({}, "6"),
    ):
        log_threads.unlink(missing_ok=True)
        run_env = {
            "HOME": str(home_threads),
            "PATH": "/usr/bin:/bin",
            **extra_env,
        }
        res_chk = subprocess.run(
            [bash_exe, str(wt_threads / "scripts" / "check.sh")],
            cwd=str(wt_threads),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_chk.returncode == 0, res_chk.stdout + res_chk.stderr
        chk_calls = log_threads.read_text(encoding="utf-8").splitlines()
        assert (
            f"CHILD-ast-grep:scan --config sgconfig.yml --threads {expected_threads}" in chk_calls
        ), chk_calls

        res_hook_linux = subprocess.run(
            [bash_exe, "-c", _hook_cmd("ast-grep")],
            cwd=str(wt_threads),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_hook_linux.returncode == 0, res_hook_linux.stderr
        assert (
            res_hook_linux.stdout.strip()
            == f"CHILD-ast-grep:scan --config sgconfig.yml --threads {expected_threads}"
        )

    # Simulated Windows (uname returns MINGW64_NT) on ast-grep hook:
    sim_win_dir = case_threads / "sim_win"
    sim_win_bin = case_threads / "sim_win_bin"
    sim_uname = sim_win_bin / "uname"
    sim_uname.parent.mkdir(parents=True, exist_ok=True)
    sim_uname.write_text("#!/usr/bin/env bash\necho MINGW64_NT-10.0\n", encoding="utf-8")
    sim_uname.chmod(0o755)
    _make_stub(sim_win_dir / ".venv" / "Scripts" / "ast-grep.exe", "SIMWIN-ast-grep")
    for extra_env, expected_threads in (
        ({"RAYON_NUM_THREADS": "1"}, "1"),
        ({"RAYON_NUM_THREADS": "1", "TIER0_AST_THREADS": "2"}, "2"),
        ({}, "6"),
    ):
        res_sim_win = subprocess.run(
            [bash_exe, "-c", _hook_cmd("ast-grep")],
            cwd=str(sim_win_dir),
            env={"HOME": str(home_threads), "PATH": f"{sim_win_bin}:/usr/bin:/bin", **extra_env},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_sim_win.returncode == 0, res_sim_win.stderr
        assert (
            res_sim_win.stdout.strip()
            == f"SIMWIN-ast-grep:scan --config sgconfig.yml --threads {expected_threads}"
        )

    # 5. Round-2 P2 #1: Canonicalize paths & block dot-alias prod venv and sibling checkout .venv
    #    while preserving intentional external custom overrides (including spaces).
    sibling_ws_venv = case_missing / "workspaces" / "noesis" / "parent-local" / ".venv"
    sibling_git_root = case_missing / "sibling-checkout"
    sibling_git_root.mkdir(parents=True, exist_ok=True)
    (sibling_git_root / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")
    sibling_git_venv = sibling_git_root / ".venv"
    _make_complete_posix_venv(sibling_ws_venv, "SIBLING-WS", log_file=log_missing)
    _make_complete_posix_venv(sibling_git_venv, "SIBLING-GIT", log_file=log_missing)

    for forbidden_env_val in (
        f"{home_missing}/noesis/./.venv",
        str(sibling_ws_venv),
        str(sibling_git_venv),
    ):
        alias_env = {
            "HOME": str(home_missing),
            "UV_PROJECT_ENVIRONMENT": forbidden_env_val,
            "VIRTUAL_ENV": forbidden_env_val,
            "PATH": f"{guard_bin}:/usr/bin:/bin",
        }
        res_chk_alias = subprocess.run(
            [bash_exe, str(wt_missing / "scripts" / "check.sh")],
            cwd=str(wt_missing),
            env=alias_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_chk_alias.returncode != 0, forbidden_env_val
        for hook_id in ("ty", "ast-grep"):
            res_hk_alias = subprocess.run(
                [bash_exe, "-c", _hook_cmd(hook_id)],
                cwd=str(wt_missing),
                env=alias_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res_hk_alias.returncode != 0, (hook_id, forbidden_env_val)
    assert not log_missing.exists(), (
        f"Dot-alias/sibling leaked execution: {log_missing.read_text(encoding='utf-8')}"
    )

    custom_spaced_linux = case_missing / "custom override with spaces"
    log_custom_linux = case_missing / "custom_linux.log"
    _make_complete_posix_venv(custom_spaced_linux, "CUSTOM", log_file=log_custom_linux)
    custom_linux_env = {
        "HOME": str(home_missing),
        "UV_PROJECT_ENVIRONMENT": str(custom_spaced_linux),
        "PATH": "/usr/bin:/bin",
    }
    res_chk_custom = subprocess.run(
        [bash_exe, str(wt_missing / "scripts" / "check.sh")],
        cwd=str(wt_missing),
        env=custom_linux_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_chk_custom.returncode == 0, res_chk_custom.stdout + res_chk_custom.stderr
    for hook_id in ("ty", "ast-grep"):
        res_hk_custom = subprocess.run(
            [bash_exe, "-c", _hook_cmd(hook_id)],
            cwd=str(wt_missing),
            env=custom_linux_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_hk_custom.returncode == 0, res_hk_custom.stderr
        assert res_hk_custom.stdout.strip().startswith(f"CUSTOM-{hook_id}:")

    # 6. Round-2 P2 #2: Translate Windows --python path when WSL check.sh invokes ty.exe.
    def _make_complete_windows_venv(venv_dir: Path, tag: str, log_file: Path | None = None) -> None:
        for tool in ("python", "pytest", "ruff", "ty", "deptry", "ast-grep", "zensical"):
            _make_stub(venv_dir / "Scripts" / f"{tool}.exe", f"{tag}-{tool}", log_file=log_file)

    case_wsl_pe = tmp_path / "case_wsl_pe"
    home_wsl_pe = case_wsl_pe / "home"
    wt_wsl_pe = case_wsl_pe / "wt"
    log_wsl_pe = case_wsl_pe / "calls.log"
    _prepare_check_repo(wt_wsl_pe, "/mnt/z/workspaces/noesis/child-wsl-pe")
    _make_complete_windows_venv(wt_wsl_pe / ".venv", "WSLPE", log_file=log_wsl_pe)
    res_wsl_pe = subprocess.run(
        [bash_exe, str(wt_wsl_pe / "scripts" / "check.sh")],
        cwd=str(wt_wsl_pe),
        env={"HOME": str(home_wsl_pe), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_wsl_pe.returncode == 0, res_wsl_pe.stdout + res_wsl_pe.stderr
    wsl_pe_calls = log_wsl_pe.read_text(encoding="utf-8").splitlines()
    ty_pe_lines = [line for line in wsl_pe_calls if line.startswith("WSLPE-ty:")]
    assert ty_pe_lines == ["WSLPE-ty:check --python .venv/Scripts/python.exe"], ty_pe_lines
    assert all("/mnt/" not in line for line in ty_pe_lines)

    # 7. Round-2 P2 #3: On MINGW/MSYS, honor explicit external Windows venv (with spaces)
    #    BEFORE failing on a partial local .venv/Scripts.
    case_mingw = tmp_path / "case_mingw_ext"
    home_mingw = case_mingw / "home"
    wt_mingw = case_mingw / "wt"
    log_mingw = case_mingw / "calls.log"
    _prepare_check_repo(wt_mingw, "/mnt/z/workspaces/noesis/child-mingw")
    partial_local_scripts = wt_mingw / ".venv" / "Scripts"
    partial_local_scripts.mkdir(parents=True, exist_ok=True)
    mingw_keep = partial_local_scripts / "keep.txt"
    mingw_keep.write_text("preserve-partial\n", encoding="utf-8")

    ext_win_venv = case_mingw / "custom win venv with spaces"
    _make_complete_windows_venv(ext_win_venv, "EXTWIN", log_file=log_mingw)

    mingw_bin = case_mingw / "mingw_bin"
    mingw_bin.mkdir(parents=True, exist_ok=True)
    (mingw_bin / "uname").write_text(
        "#!/usr/bin/env bash\necho MINGW64_NT-10.0\n", encoding="utf-8"
    )
    (mingw_bin / "uname").chmod(0o755)
    (mingw_bin / "cygpath").write_text(
        '#!/usr/bin/env bash\nprintf "C:%s\\n" "${2//\\//\\\\}"\n',
        encoding="utf-8",
    )
    (mingw_bin / "cygpath").chmod(0o755)

    for env_key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV"):
        log_mingw.unlink(missing_ok=True)
        mingw_env = {
            "HOME": str(home_mingw),
            env_key: str(ext_win_venv),
            "TIER0_AST_THREADS": "2",
            "PATH": f"{mingw_bin}:/usr/bin:/bin",
        }
        res_mingw_chk = subprocess.run(
            [bash_exe, str(wt_mingw / "scripts" / "check.sh")],
            cwd=str(wt_mingw),
            env=mingw_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_mingw_chk.returncode == 0, res_mingw_chk.stdout + res_mingw_chk.stderr
        mingw_calls = log_mingw.read_text(encoding="utf-8").splitlines()
        assert any(
            line.startswith("EXTWIN-ty:check --python C:\\")
            and line.endswith("\\Scripts\\python.exe")
            for line in mingw_calls
        ), mingw_calls
        assert "EXTWIN-ast-grep:scan --config sgconfig.yml --threads 2" in mingw_calls, mingw_calls

        res_mingw_ty = subprocess.run(
            [bash_exe, "-c", _hook_cmd("ty")],
            cwd=str(wt_mingw),
            env=mingw_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_mingw_ty.returncode == 0, res_mingw_ty.stderr
        assert res_mingw_ty.stdout.strip().startswith("EXTWIN-ty:check --python C:\\")

        res_mingw_ag = subprocess.run(
            [bash_exe, "-c", _hook_cmd("ast-grep")],
            cwd=str(wt_mingw),
            env=mingw_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_mingw_ag.returncode == 0, res_mingw_ag.stderr
        assert (
            res_mingw_ag.stdout.strip() == "EXTWIN-ast-grep:scan --config sgconfig.yml --threads 2"
        )
        assert mingw_keep.is_file()

    # 8. Final P2 #1: Linked production ($HOME/noesis/.venv -> store) and linked sibling
    #    (<other-worktree>/.venv -> store) symlinks MUST still be rejected in empty children.
    case_sym = tmp_path / "case_symlinks"
    home_sym = case_sym / "home"
    wt_sym = case_sym / "wt"
    log_sym = case_sym / "calls.log"
    _prepare_check_repo(wt_sym, "/mnt/z/workspaces/noesis/child-sym")
    prod_store = case_sym / "prod-store"
    sib_store = case_sym / "sib-store"
    _make_complete_posix_venv(prod_store, "LINKED-PROD", log_file=log_sym)
    _make_complete_posix_venv(sib_store, "LINKED-SIB", log_file=log_sym)
    (home_sym / "noesis").mkdir(parents=True, exist_ok=True)
    linked_prod = home_sym / "noesis" / ".venv"
    linked_prod.symlink_to(prod_store)
    linked_sib_git_root = case_sym / "sib-git"
    linked_sib_git_root.mkdir(parents=True, exist_ok=True)
    (linked_sib_git_root / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")
    linked_sib_git = linked_sib_git_root / ".venv"
    linked_sib_git.symlink_to(sib_store)
    linked_sib_ws_root = case_sym / "workspaces" / "noesis" / "parent-linked"
    linked_sib_ws_root.mkdir(parents=True, exist_ok=True)
    linked_sib_ws = linked_sib_ws_root / ".venv"
    linked_sib_ws.symlink_to(sib_store)

    for linked_val in (
        str(linked_prod),
        f"{home_sym}/noesis/./.venv",
        str(prod_store),
        str(linked_sib_git),
        str(linked_sib_ws),
    ):
        sym_env = {
            "HOME": str(home_sym),
            "UV_PROJECT_ENVIRONMENT": linked_val,
            "VIRTUAL_ENV": linked_val,
            "PATH": f"{guard_bin}:/usr/bin:/bin",
        }
        res_sym_chk = subprocess.run(
            [bash_exe, str(wt_sym / "scripts" / "check.sh")],
            cwd=str(wt_sym),
            env=sym_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_sym_chk.returncode != 0, linked_val
        for hook_id in ("ty", "ast-grep"):
            res_sym_hk = subprocess.run(
                [bash_exe, "-c", _hook_cmd(hook_id)],
                cwd=str(wt_sym),
                env=sym_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res_sym_hk.returncode != 0, (hook_id, linked_val)
    assert not log_sym.exists(), (
        f"Linked prod/sibling leaked execution: {log_sym.read_text(encoding='utf-8')}"
    )

    # 9. Final P2 #2: Sequential converter fallback (failing cygpath -> working wslpath)
    #    and fail-closed exit 1 with 0 ty.exe calls when both converters fail.
    case_conv = tmp_path / "case_converter"
    home_conv = case_conv / "home"
    wt_conv = case_conv / "wt"
    log_conv = case_conv / "calls.log"
    _prepare_check_repo(wt_conv, "/mnt/z/workspaces/noesis/child-conv")
    ext_win_conv = case_conv / "ext win spaced"
    _make_complete_windows_venv(ext_win_conv, "EXTCONV", log_file=log_conv)

    # 9a. Failing cygpath (exit 1) + working wslpath -> falls over cleanly to wslpath, exit 0.
    conv_ok_bin = case_conv / "conv_ok_bin"
    conv_ok_bin.mkdir(parents=True, exist_ok=True)
    (conv_ok_bin / "cygpath").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    (conv_ok_bin / "cygpath").chmod(0o755)
    (conv_ok_bin / "wslpath").write_text(
        '#!/usr/bin/env bash\nprintf "Z:%s\\n" "${2//\\//\\\\}"\n',
        encoding="utf-8",
    )
    (conv_ok_bin / "wslpath").chmod(0o755)
    res_conv_ok = subprocess.run(
        [bash_exe, str(wt_conv / "scripts" / "check.sh")],
        cwd=str(wt_conv),
        env={
            "HOME": str(home_conv),
            "UV_PROJECT_ENVIRONMENT": str(ext_win_conv),
            "PATH": f"{conv_ok_bin}:/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_conv_ok.returncode == 0, res_conv_ok.stdout + res_conv_ok.stderr
    conv_calls = log_conv.read_text(encoding="utf-8").splitlines()
    assert any(
        line.startswith("EXTCONV-ty:check --python Z:\\") and line.endswith("\\Scripts\\python.exe")
        for line in conv_calls
    ), conv_calls

    # 9b. Both cygpath and wslpath fail -> fail closed with exit 1, diagnostic, 0 ty.exe calls.
    log_conv.unlink(missing_ok=True)
    conv_fail_bin = case_conv / "conv_fail_bin"
    conv_fail_bin.mkdir(parents=True, exist_ok=True)
    for conv_tool in ("cygpath", "wslpath"):
        (conv_fail_bin / conv_tool).write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        (conv_fail_bin / conv_tool).chmod(0o755)
    res_conv_fail = subprocess.run(
        [bash_exe, str(wt_conv / "scripts" / "check.sh")],
        cwd=str(wt_conv),
        env={
            "HOME": str(home_conv),
            "UV_PROJECT_ENVIRONMENT": str(ext_win_conv),
            "PATH": f"{conv_fail_bin}:/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_conv_fail.returncode != 0
    assert "Unable to translate Windows --python path" in res_conv_fail.stderr
    assert not log_conv.exists(), (
        f"ty.exe should not run when conversion fails: {log_conv.read_text(encoding='utf-8')}"
    )

    # 10. Round-3 P2 #1: Strict exit-code + drive/UNC validation across check.sh & ty hook
    #     (reject noisy nonzero "unconverted" and POSIX "/mnt/..." stdout; fail closed on MINGW).
    conv_noisy_bin = case_conv / "conv_noisy_bin"
    conv_noisy_bin.mkdir(parents=True, exist_ok=True)
    (conv_noisy_bin / "cygpath").write_text(
        '#!/usr/bin/env bash\necho "unconverted"\nexit 1\n',
        encoding="utf-8",
    )
    (conv_noisy_bin / "cygpath").chmod(0o755)
    (conv_noisy_bin / "wslpath").write_text(
        "#!/usr/bin/env bash\nprintf '%s%s\\n' '\\\\wsl.localhost\\Noesis' \"${2//\\//\\\\}\"\n",
        encoding="utf-8",
    )
    (conv_noisy_bin / "wslpath").chmod(0o755)
    res_noisy = subprocess.run(
        [bash_exe, str(wt_conv / "scripts" / "check.sh")],
        cwd=str(wt_conv),
        env={
            "HOME": str(home_conv),
            "UV_PROJECT_ENVIRONMENT": str(ext_win_conv),
            "PATH": f"{conv_noisy_bin}:/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_noisy.returncode == 0, res_noisy.stdout + res_noisy.stderr
    noisy_calls = log_conv.read_text(encoding="utf-8").splitlines()
    assert any(
        line.startswith("EXTCONV-ty:check --python \\\\wsl.localhost\\Noesis\\")
        for line in noisy_calls
    ), noisy_calls

    # 10b. First converter exits 0 with POSIX "/mnt/..." -> rejected, falls over to wslpath.
    log_conv.unlink(missing_ok=True)
    conv_posix_bin = case_conv / "conv_posix_bin"
    conv_posix_bin.mkdir(parents=True, exist_ok=True)
    (conv_posix_bin / "cygpath").write_text(
        '#!/usr/bin/env bash\nprintf "/mnt/z/bogus/python.exe\\n"\nexit 0\n',
        encoding="utf-8",
    )
    (conv_posix_bin / "cygpath").chmod(0o755)
    (conv_posix_bin / "wslpath").write_text(
        '#!/usr/bin/env bash\nprintf "Z:%s\\n" "${2//\\//\\\\}"\n',
        encoding="utf-8",
    )
    (conv_posix_bin / "wslpath").chmod(0o755)
    res_posix_fb = subprocess.run(
        [bash_exe, str(wt_conv / "scripts" / "check.sh")],
        cwd=str(wt_conv),
        env={
            "HOME": str(home_conv),
            "UV_PROJECT_ENVIRONMENT": str(ext_win_conv),
            "PATH": f"{conv_posix_bin}:/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_posix_fb.returncode == 0, res_posix_fb.stdout + res_posix_fb.stderr
    posix_fb_calls = log_conv.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("EXTCONV-ty:check --python Z:\\") for line in posix_fb_calls), (
        posix_fb_calls
    )

    # 10c. Both converters print "unconverted" (exit 0) -> fail closed with 0 ty.exe calls
    #      in BOTH scripts/check.sh AND simulated MINGW ty hook.
    log_conv.unlink(missing_ok=True)
    conv_bad_bin = case_conv / "conv_bad_bin"
    conv_bad_bin.mkdir(parents=True, exist_ok=True)
    for conv_tool in ("cygpath", "wslpath"):
        (conv_bad_bin / conv_tool).write_text(
            '#!/usr/bin/env bash\necho "unconverted"\nexit 0\n',
            encoding="utf-8",
        )
        (conv_bad_bin / conv_tool).chmod(0o755)
    (conv_bad_bin / "uname").write_text(
        "#!/usr/bin/env bash\necho MINGW64_NT-10.0\n", encoding="utf-8"
    )
    (conv_bad_bin / "uname").chmod(0o755)
    bad_mingw_env = {
        "HOME": str(home_conv),
        "UV_PROJECT_ENVIRONMENT": str(ext_win_conv),
        "PATH": f"{conv_bad_bin}:/usr/bin:/bin",
    }
    res_bad_chk = subprocess.run(
        [bash_exe, str(wt_conv / "scripts" / "check.sh")],
        cwd=str(wt_conv),
        env=bad_mingw_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad_chk.returncode != 0
    res_bad_ty = subprocess.run(
        [bash_exe, "-c", _hook_cmd("ty")],
        cwd=str(wt_conv),
        env=bad_mingw_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad_ty.returncode != 0
    assert "Unable to translate Windows --python path" in res_bad_ty.stderr
    assert not log_conv.exists(), (
        f"ty.exe ran on unconverted path: {log_conv.read_text(encoding='utf-8')}"
    )

    # 11. Round-3 P2 #2: Symlinked production checkout root (/mnt/z/noesis -> target)
    #     with tools in $HOME/noesis/.venv succeeds across check.sh + both hooks,
    #     while non-prod child worktrees still reject prod venvs.
    case_prod_sym = tmp_path / "case_prod_sym"
    home_prod_sym = case_prod_sym / "home"
    prod_target = case_prod_sym / "storage" / "prod-repo"
    log_prod_sym = case_prod_sym / "prod_calls.log"
    _prepare_check_repo(prod_target, str(prod_target))
    prod_home_venv = home_prod_sym / "noesis" / ".venv"
    _make_complete_posix_venv(prod_home_venv, "PRODSYM", log_file=log_prod_sym)

    real_rp = shutil.which("realpath")
    assert real_rp is not None
    rp_shim_bin = case_prod_sym / "rp_bin"
    rp_shim_bin.mkdir(parents=True, exist_ok=True)
    (rp_shim_bin / "realpath").write_text(
        "#!/usr/bin/env bash\n"
        'for a in "$@"; do last="$a"; done\n'
        'if [[ "$last" == "/mnt/z/noesis" ]]; then\n'
        f'  printf "%s\\n" "{prod_target.resolve()}"\n'
        "  exit 0\n"
        "fi\n"
        f'exec "{real_rp}" "$@"\n',
        encoding="utf-8",
    )
    (rp_shim_bin / "realpath").chmod(0o755)

    for prod_extra in ({}, {"UV_PROJECT_ENVIRONMENT": str(prod_home_venv)}):
        log_prod_sym.unlink(missing_ok=True)
        prod_env = {
            "HOME": str(home_prod_sym),
            "PATH": f"{rp_shim_bin}:/usr/bin:/bin",
            **prod_extra,
        }
        res_ps_chk = subprocess.run(
            [bash_exe, str(prod_target / "scripts" / "check.sh")],
            cwd=str(prod_target),
            env=prod_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ps_chk.returncode == 0, res_ps_chk.stdout + res_ps_chk.stderr
        assert all(
            line.startswith("PRODSYM-")
            for line in log_prod_sym.read_text(encoding="utf-8").splitlines()
        )
        for hook_id in ("ty", "ast-grep"):
            res_ps_hk = subprocess.run(
                [bash_exe, "-c", _hook_cmd(hook_id)],
                cwd=str(prod_target),
                env=prod_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res_ps_hk.returncode == 0, res_ps_hk.stderr
            assert res_ps_hk.stdout.strip().startswith(f"PRODSYM-{hook_id}:")

    # Non-prod child worktree with the SAME symlinked /mnt/z/noesis still rejects prod venvs.
    child_with_sym_prod = case_prod_sym / "child-wt"
    log_child_sym_prod = case_prod_sym / "child_calls.log"
    _prepare_check_repo(child_with_sym_prod, "/mnt/z/workspaces/noesis/child-sym-prod")
    _make_complete_posix_venv(prod_target / ".venv", "PRODTARGET", log_file=log_child_sym_prod)
    for bad_prod_val in (str(prod_home_venv), str(prod_target / ".venv")):
        bad_env = {
            "HOME": str(home_prod_sym),
            "UV_PROJECT_ENVIRONMENT": bad_prod_val,
            "VIRTUAL_ENV": bad_prod_val,
            "PATH": f"{rp_shim_bin}:/usr/bin:/bin",
        }
        assert (
            subprocess.run(
                [bash_exe, str(child_with_sym_prod / "scripts" / "check.sh")],
                cwd=str(child_with_sym_prod),
                env=bad_env,
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            != 0
        )
        for hook_id in ("ty", "ast-grep"):
            assert (
                subprocess.run(
                    [bash_exe, "-c", _hook_cmd(hook_id)],
                    cwd=str(child_with_sym_prod),
                    env=bad_env,
                    capture_output=True,
                    text=True,
                    check=False,
                ).returncode
                != 0
            )
    assert not log_child_sym_prod.exists()

    # 12. Round-3 P2 #3: WSL spaced external Windows venv honored in BOTH ty & ast-grep hooks
    #     (via UV_PROJECT_ENVIRONMENT and via VIRTUAL_ENV) with translated Windows --python.
    case_wsl_ext = tmp_path / "case_wsl_ext_win"
    home_wsl_ext = case_wsl_ext / "home"
    wt_wsl_ext = case_wsl_ext / "wt"
    log_wsl_ext = case_wsl_ext / "calls.log"
    _write_mnt_bootstrap_shim(wt_wsl_ext, "/mnt/z/workspaces/noesis/child-wsl-ext")
    ext_wsl_win = case_wsl_ext / "wsl external win venv"
    _make_complete_windows_venv(ext_wsl_win, "WSLEXT", log_file=log_wsl_ext)
    for env_key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV"):
        wsl_ext_env = {
            "HOME": str(home_wsl_ext),
            env_key: str(ext_wsl_win),
            "TIER0_AST_THREADS": "2",
            "PATH": f"{conv_ok_bin}:/usr/bin:/bin",
        }
        res_wsl_ext_ty = subprocess.run(
            [bash_exe, "-c", _hook_cmd("ty")],
            cwd=str(wt_wsl_ext),
            env=wsl_ext_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_wsl_ext_ty.returncode == 0, res_wsl_ext_ty.stderr
        assert res_wsl_ext_ty.stdout.strip().startswith("WSLEXT-ty:check --python Z:\\")
        assert res_wsl_ext_ty.stdout.strip().endswith(
            "\\Scripts\\python.exe src tests scripts evals"
        )
        res_wsl_ext_ag = subprocess.run(
            [bash_exe, "-c", _hook_cmd("ast-grep")],
            cwd=str(wt_wsl_ext),
            env=wsl_ext_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_wsl_ext_ag.returncode == 0, res_wsl_ext_ag.stderr
        assert (
            res_wsl_ext_ag.stdout.strip()
            == "WSLEXT-ast-grep:scan --config sgconfig.yml --threads 2"
        )


class _FakeOmniRouteHttpResponse:
    def __init__(
        self,
        body: bytes,
        status: int = 200,
        headers: dict[str, Any] | None = None,
    ) -> None:
        self._body = body
        self._offset = 0
        self.status = status
        if headers is not None:
            self.headers = headers

    def read(self, amt: int = -1) -> bytes:
        if self._offset >= len(self._body):
            return b""
        if amt is not None and amt >= 0:
            chunk = self._body[self._offset : self._offset + amt]
            self._offset += len(chunk)
            return chunk
        chunk = self._body[self._offset :]
        self._offset = len(self._body)
        return chunk

    def __enter__(self) -> _FakeOmniRouteHttpResponse:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


def _build_codex_pre_reset_payload() -> dict[str, Any]:
    """Synthetic Codex snapshot mirroring long-horizon Pro active vs sooner-resetting alternates."""
    return {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "codex-pro-late",
                "accounts": [
                    {
                        "id": "codex-pro-late",
                        "email": "pro.owner@example.com",
                        "providerAccountId": "prov-pro",
                    },
                    {
                        "id": "codex-soonest",
                        "email": "soonest@example.com",
                        "providerAccountId": "prov-soonest",
                    },
                    {
                        "id": "codex-mid",
                        "email": "mid@example.com",
                        "providerAccountId": "prov-mid",
                    },
                ],
                "systemDefault": {
                    "hasAuth": True,
                    "email": "sys.codex@example.com",
                    "providerAccountId": "prov-sys",
                },
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "planType": "pro",
                    "weekly": {
                        "usedPercent": 3,
                        "resetsAt": 1796847457000,
                        "resetDescription": "Wed 3:17 PM",
                    },
                    "rateLimitResetCredits": {
                        "availableCount": 2,
                        "totalEarnedCount": 0,
                        "nextExpiresAt": 1797105956458,
                    },
                    "extraUsage": {
                        "balance": 51059.83,
                        "unit": "credits",
                        "unlimited": False,
                        "enabled": True,
                        "disabledReason": None,
                        "resetsAt": None,
                    },
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "codex-soonest",
                        "rateLimits": {
                            "status": "ok",
                            "planType": "prolite",
                            "weekly": {
                                "usedPercent": 61,
                                "resetsAt": 1796791538000,
                                "resetDescription": "Tue 11:45 PM",
                            },
                            "rateLimitResetCredits": {
                                "availableCount": 2,
                                "totalEarnedCount": 0,
                                "nextExpiresAt": 1797114153063,
                            },
                        },
                    },
                    {
                        "accountId": "codex-mid",
                        "rateLimits": {
                            "status": "ok",
                            "planType": "prolite",
                            "weekly": {
                                "usedPercent": 12,
                                "resetsAt": 1796847243000,
                                "resetDescription": "Wed 3:14 PM",
                            },
                            "rateLimitResetCredits": {
                                "availableCount": 1,
                                "totalEarnedCount": 0,
                                "nextExpiresAt": 1798265508604,
                            },
                        },
                    },
                    {
                        "accountId": "codex-system-default",
                        "rateLimits": {
                            "status": "ok",
                            "planType": "free",
                            "session": {
                                "usedPercent": 9,
                                "resetsAt": 1798687519000,
                                "resetDescription": "Wed 10:25 PM",
                            },
                            "rateLimitResetCredits": {
                                "availableCount": 2,
                                "totalEarnedCount": 0,
                                "credits": [
                                    {"status": "available", "expiresAt": 1797113931825},
                                    {"status": "available", "expiresAt": 1798264236803},
                                ],
                            },
                        },
                    },
                ],
            },
        },
    }


def _build_claude_stale_and_exhausted_payload() -> dict[str, Any]:
    """Synthetic Claude snapshot with healthy active, exhausted alternates, and stale tokens."""
    return {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": "claude-active-ok",
                "accounts": [
                    {
                        "id": "claude-active-ok",
                        "email": "active.claude@example.com",
                        "organizationUuid": "org-active",
                    },
                    {
                        "id": "claude-exhausted",
                        "email": "exhausted.claude@example.com",
                        "organizationUuid": "org-exhausted",
                    },
                    {
                        "id": "ab4272d8-stale",
                        "email": "stale.one@example.com",
                        "organizationUuid": "org-stale-1",
                    },
                    {
                        "id": "f178506a-stale",
                        "email": "stale.two@example.com",
                        "organizationUuid": "org-stale-2",
                    },
                ],
                "systemDefaultEmail": "sys.claude@example.com",
                "systemDefaultOrganizationUuid": "org-sys",
            },
            "rateLimits": {
                "claude": {
                    "status": "ok",
                    "planType": "max_20x",
                    "weekly": {
                        "usedPercent": 28,
                        "resetsAt": 1796785200187,
                        "resetDescription": "Tue 10:00 PM",
                    },
                    "fableWeekly": {
                        "usedPercent": 34,
                        "resetsAt": 1796785200187,
                        "resetDescription": "Tue 10:00 PM",
                    },
                    "extraUsage": None,
                },
                "inactiveClaudeAccounts": [
                    {
                        "accountId": "claude-exhausted",
                        "rateLimits": {
                            "status": "ok",
                            "planType": "max_20x",
                            "weekly": {
                                "usedPercent": 100,
                                "resetsAt": 1796630399512,
                                "resetDescription": "Mon 2:59 AM",
                            },
                            "extraUsage": {
                                "balance": None,
                                "unit": "currency",
                                "currencyCode": "USD",
                                "enabled": False,
                                "disabledReason": "out_of_credits",
                                "spent": 0,
                                "spendLimit": 700,
                                "spentPercent": 0,
                            },
                        },
                    },
                    {
                        "accountId": "ab4272d8-stale",
                        "rateLimits": {
                            "status": "error",
                            "usageMetadata": {"failureKind": "stale-token"},
                        },
                    },
                    {
                        "accountId": "f178506a-stale",
                        "rateLimits": {
                            "status": "error",
                            "usageMetadata": {"failureKind": "stale-token"},
                        },
                    },
                    {
                        "accountId": "claude-system-default",
                        "rateLimits": {
                            "status": "ok",
                            "planType": "max_20x",
                            "weekly": {
                                "usedPercent": 90,
                                "resetsAt": 1796738399714,
                                "resetDescription": "Tue 8:59 AM",
                            },
                        },
                    },
                ],
            },
        },
    }


# Fixed deterministic evaluation clock strictly before all Dec 2026 fixture reset deadlines.
_FIXED_DEC_2026_NOW_MS = 1_796_500_000_000


def _clear_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "BIFROST_BASE_URL",
        "NOESIS_GATEWAY_BASE_URL",
        "GATEWAY_BASE_URL",
        "OMNIROUTE_BASE_URL",
    ):
        monkeypatch.delenv(env_key, raising=False)


def test_pre_reset_drain_rotates_to_soonest_resetting_healthy_account() -> None:
    from scripts import orca_account_failover as failover

    payload = _build_codex_pre_reset_payload()
    assert failover.DEFAULT_THRESHOLD_PCT == 82.0
    assert failover.DEFAULT_STRATEGY == "pre-reset-drain"

    decision = failover.evaluate_agent_failover(payload, "codex", now_ms=_FIXED_DEC_2026_NOW_MS)
    assert decision["strategy"] == "pre-reset-drain"
    assert decision["threshold_pct"] == 82.0
    assert decision["needs_switch"] is True
    assert decision["switch_reason"] == "pre_reset_drain"
    assert decision["recommended_target"] == "codex-soonest"
    # Wave 44A excludes "system" by default (2 managed alternates; 3 with allow_system_target=True).
    assert decision["healthy_alternates_count"] == 2
    assert (
        failover.evaluate_agent_failover(
            payload, "codex", now_ms=_FIXED_DEC_2026_NOW_MS, allow_system_target=True
        )["healthy_alternates_count"]
        == 3
    )
    assert decision["pinned_worker_warning"]["may_have_pinned_workers"] is True
    assert decision["pinned_worker_warning"]["previous_account_id"] == "codex-pro-late"
    assert decision["pinned_worker_warning"]["target_account_id"] == "codex-soonest"
    assert decision["pinned_worker_warning"]["applied"] is False

    # Under lowest-usage, healthy active 3% account is kept without pre-reset churn.
    lowest_keep = failover.evaluate_agent_failover(
        payload, "codex", strategy="lowest-usage", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert lowest_keep["strategy"] == "lowest-usage"
    assert lowest_keep["needs_switch"] is False
    assert lowest_keep["switch_reason"] is None
    assert lowest_keep["recommended_target"] is None
    assert lowest_keep["pinned_worker_warning"]["may_have_pinned_workers"] is False

    # When active crosses the 82% watermark, pre-reset-drain vs lowest-usage pick differently.
    payload_high = json.loads(json.dumps(payload))
    payload_high["result"]["rateLimits"]["codex"]["weekly"]["usedPercent"] = 82.0
    dec_pre_reset = failover.evaluate_agent_failover(
        payload_high, "codex", strategy="pre-reset-drain", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec_pre_reset["needs_switch"] is True
    assert dec_pre_reset["switch_reason"] == "watermark_threshold"
    assert dec_pre_reset["recommended_target"] == "codex-soonest"

    dec_lowest = failover.evaluate_agent_failover(
        payload_high, "codex", strategy="lowest-usage", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec_lowest["needs_switch"] is True
    assert dec_lowest["switch_reason"] == "watermark_threshold"
    assert dec_lowest["recommended_target"] == "codex-mid"


def test_pre_reset_drain_null_resets_at_and_deterministic_tie_breaking() -> None:
    from scripts import orca_account_failover as failover

    payload = {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": "acc-over",
                "accounts": [
                    {"id": "acc-over", "email": "over@example.com", "organizationUuid": "o0"},
                    {"id": "acc-no-reset", "email": "nr@example.com", "organizationUuid": "o1"},
                    {"id": "acc-tie-b", "email": "tb@example.com", "organizationUuid": "o2"},
                    {"id": "acc-tie-a", "email": "ta@example.com", "organizationUuid": "o3"},
                    {"id": "acc-iso-soon", "email": "iso@example.com", "organizationUuid": "o4"},
                ],
            },
            "rateLimits": {
                "claude": {"status": "ok", "weekly": {"usedPercent": 85}},
                "inactiveClaudeAccounts": [
                    {
                        "accountId": "acc-no-reset",
                        "rateLimits": {"status": "ok", "weekly": {"usedPercent": 1}},
                    },
                    {
                        "accountId": "acc-tie-b",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 20, "resetsAt": 1796800000000},
                        },
                    },
                    {
                        "accountId": "acc-tie-a",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 20, "resetsAt": 1796800000000},
                        },
                    },
                    {
                        "accountId": "acc-iso-soon",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {
                                "usedPercent": 70,
                                "resetsAt": "2026-12-08T12:00:00Z",
                            },
                        },
                    },
                ],
            },
        },
    }
    dec = failover.evaluate_agent_failover(
        payload, "claude", strategy="pre-reset-drain", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec["recommended_target"] == "acc-iso-soon"

    # Removing acc-iso-soon breaks the identical resetsAt & usage tie cleanly to acc-tie-a.
    payload["result"]["claude"]["accounts"] = [
        acc for acc in payload["result"]["claude"]["accounts"] if acc["id"] != "acc-iso-soon"
    ]
    dec_tie = failover.evaluate_agent_failover(
        payload, "claude", strategy="pre-reset-drain", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec_tie["recommended_target"] == "acc-tie-a"

    # Removing both known-reset accounts falls back cleanly to unknown resetsAt (acc-no-reset).
    payload["result"]["claude"]["accounts"] = [
        acc
        for acc in payload["result"]["claude"]["accounts"]
        if acc["id"] not in {"acc-tie-a", "acc-tie-b"}
    ]
    dec_unknown = failover.evaluate_agent_failover(
        payload, "claude", strategy="pre-reset-drain", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec_unknown["recommended_target"] == "acc-no-reset"


def test_watermark_threshold_override_and_fail_closed_validation() -> None:
    from scripts import orca_account_failover as failover

    payload = _build_claude_stale_and_exhausted_payload()
    payload["result"]["rateLimits"]["claude"]["weekly"]["usedPercent"] = 81.9

    dec_below = failover.evaluate_agent_failover(payload, "claude", now_ms=_FIXED_DEC_2026_NOW_MS)
    assert dec_below["needs_switch"] is False
    assert dec_below["healthy_alternates_count"] == 0

    payload["result"]["rateLimits"]["claude"]["weekly"]["usedPercent"] = 82.0
    dec_at = failover.evaluate_agent_failover(payload, "claude", now_ms=_FIXED_DEC_2026_NOW_MS)
    assert dec_at["needs_switch"] is True
    assert dec_at["switch_reason"] == "watermark_threshold"
    assert dec_at["recommended_target"] is None

    payload["result"]["rateLimits"]["claude"]["weekly"]["usedPercent"] = 85.0
    dec_override = failover.evaluate_agent_failover(
        payload, "claude", threshold_pct=90.0, now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec_override["needs_switch"] is False
    assert dec_override["threshold_pct"] == 90.0

    with pytest.raises(ValueError, match="Unsupported failover strategy"):
        failover.evaluate_agent_failover(
            payload, "claude", strategy="random-guess", now_ms=_FIXED_DEC_2026_NOW_MS
        )
    for bad_thresh in (0.0, -10.0, 100.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="threshold_pct"):
            failover.evaluate_agent_failover(
                payload, "claude", threshold_pct=bad_thresh, now_ms=_FIXED_DEC_2026_NOW_MS
            )


def test_stale_token_reset_credits_extra_usage_and_pinned_worker_telemetry() -> None:
    from scripts import orca_account_failover as failover

    claude_payload = _build_claude_stale_and_exhausted_payload()
    claude_dec = failover.evaluate_agent_failover(
        claude_payload, "claude", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert claude_dec["needs_switch"] is False
    assert claude_dec["stale_accounts_count"] == 2
    assert {s["account_id"] for s in claude_dec["stale_accounts"]} == {
        "ab4272d8-stale",
        "f178506a-stale",
    }
    assert all(s["failure_kind"] == "stale-token" for s in claude_dec["stale_accounts"])
    assert claude_dec["extra_usage_summary"]["enabled_accounts_count"] == 0
    assert claude_dec["extra_usage_summary"]["accounts_reporting"] == 1
    assert claude_dec["extra_usage_summary"]["by_account"][0]["disabled_reason"] == "out_of_credits"
    assert claude_dec["extra_usage_summary"]["by_account"][0]["spend_limit"] == 700.0

    active_stale_payload = json.loads(json.dumps(claude_payload))
    active_stale_payload["result"]["rateLimits"]["claude"] = {
        "status": "error",
        "usageMetadata": {"failureKind": "stale-token"},
    }
    active_stale_payload["result"]["rateLimits"]["inactiveClaudeAccounts"][3]["rateLimits"][
        "weekly"
    ]["usedPercent"] = 25
    dec_stale_active = failover.evaluate_agent_failover(
        active_stale_payload, "claude", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    assert dec_stale_active["needs_switch"] is True
    assert dec_stale_active["switch_reason"] == "stale_token"
    assert dec_stale_active["recommended_target"] is None
    assert dec_stale_active["stale_accounts_count"] == 3
    dec_stale_active_optin = failover.evaluate_agent_failover(
        active_stale_payload, "claude", now_ms=_FIXED_DEC_2026_NOW_MS, allow_system_target=True
    )
    assert dec_stale_active_optin["recommended_target"] == "system"

    codex_payload = _build_codex_pre_reset_payload()
    codex_dec = failover.evaluate_agent_failover(
        codex_payload, "codex", now_ms=_FIXED_DEC_2026_NOW_MS
    )
    credits_summary = codex_dec["reset_credits_summary"]
    assert credits_summary["total_available_count"] == 7
    assert credits_summary["accounts_with_credits"] == 4
    assert credits_summary["next_expires_at_ms"] == 1797105956458
    assert credits_summary["next_expires_at_utc"] is not None
    extra_summary = codex_dec["extra_usage_summary"]
    assert extra_summary["enabled_accounts_count"] == 1
    assert extra_summary["by_account"][0]["balance"] == pytest.approx(51059.83)
    assert extra_summary["by_account"][0]["unit"] == "credits"


def test_extended_omniroute_probe_providers_banked_api_sota_combos_and_playground_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    _clear_gateway_env(monkeypatch)
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:20128"
    assert failover.probe_gateway_health is failover.probe_bifrost_health

    def _forbid_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("transport must not be invoked for non-loopback host")

    monkeypatch.setattr(failover, "_gateway_open", _forbid_open)
    for probe_fn in (failover.probe_bifrost_health, failover.probe_omniroute_health):
        refused = probe_fn("https://remote.example:20129")
        assert refused["reachable"] is False
        assert refused["healthy"] is False
        assert refused["base_url"] == "<refused>"
        assert refused["error"] == "non_loopback_base_url_refused"
        assert refused["provider_model_counts"] == {}
        assert refused["banked_anthropic_ready"] is False
        assert refused["banked_openai_ready"] is False
        assert refused["local_ollama_ready"] is False
        assert refused["local_vllm_ready"] is False
        assert refused["sota_combos_present"] == []
        assert refused["playground_only"] is False

    # Bifrost :20129 with local Ollama/vLLM + banked API-key models (no combo rows needed).
    bifrost_body = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "anthropic/claude-fable-5-2", "owned_by": "anthropic"},
                {"id": "openai/gpt-6.2-astra", "owned_by": "openai"},
                {"id": "ollama/qwen3-coder", "owned_by": "ollama"},
                {"id": "vllm/deepseek-r1", "owned_by": "vllm"},
            ],
        }
    ).encode("utf-8")
    health_ok_body = json.dumps({"status": "ok"}).encode("utf-8")

    def _bifrost_mock_open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
        if req.full_url.endswith("/health"):
            return _FakeOmniRouteHttpResponse(health_ok_body, status=200)
        return _FakeOmniRouteHttpResponse(bifrost_body, status=200)

    monkeypatch.setattr(failover, "_gateway_open", _bifrost_mock_open)
    res_bifrost = failover.probe_bifrost_health("http://127.0.0.1:20129")
    assert res_bifrost["gateway_kind"] == "bifrost"
    assert res_bifrost["reachable"] is True
    assert res_bifrost["health_endpoint_ok"] is True
    assert res_bifrost["healthy"] is True
    assert res_bifrost["consumer_oauth_proxying_allowed"] is False
    assert res_bifrost["banked_anthropic_ready"] is True
    assert res_bifrost["banked_openai_ready"] is True
    assert res_bifrost["local_ollama_ready"] is True
    assert res_bifrost["local_vllm_ready"] is True
    assert res_bifrost["verified_paid_providers"] == ["anthropic", "openai"]
    assert res_bifrost["local_self_hosted_providers"] == ["ollama", "vllm"]
    assert res_bifrost["eligible_providers"] == ["anthropic", "ollama", "openai", "vllm"]
    assert res_bifrost["warnings"] == []

    # Backwards-compatible probe_omniroute_health alias preserves allowlisted combo parsing.
    full_body = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": "noesis/coding-sota", "owned_by": "combo"},
                {"id": "noesis/anthropic-cached-1h", "owned_by": "combo"},
                {"id": "noesis/openai-cached-24h", "owned_by": "combo"},
                {"id": "noesis/cross-family-eval", "owned_by": "combo"},
                {"id": "anthropic/claude-fable-5-2", "owned_by": "anthropic"},
                {"id": "openai/gpt-6.2-astra", "owned_by": "openai"},
            ],
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        failover,
        "_gateway_open",
        lambda _req, *, timeout=3.0: _FakeOmniRouteHttpResponse(full_body, status=200),
    )
    res_full = failover.probe_omniroute_health("http://127.0.0.1:20129")
    assert res_full["healthy"] is True
    assert res_full["banked_anthropic_ready"] is True
    assert res_full["banked_openai_ready"] is True
    assert res_full["rejected_combo_ids_count"] == 1
    assert res_full["default_coding_combo_available"] is True
    assert res_full["sota_combos_present"] == [
        "noesis/anthropic-cached-1h",
        "noesis/coding-sota",
        "noesis/cross-family-eval",
        "noesis/openai-cached-24h",
    ]
    assert res_full["noesis_combos_present"] == [
        "noesis/anthropic-cached-1h",
        "noesis/coding-sota",
        "noesis/cross-family-eval",
        "noesis/openai-cached-24h",
    ]
    assert res_full["warnings"] == []

    playground_only_body = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "auto/best-free", "owned_by": "combo"},
                {"id": "aihorde/2DN", "owned_by": "aihorde"},
                {"id": "ddgw/gpt-5.4-mini", "owned_by": "duckduckgo-web"},
                {"id": "cfp/zai-org/glm-5.2", "owned_by": "cloudflare-playground"},
            ],
        }
    ).encode("utf-8")

    def _pg_mock_open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
        if req.full_url.endswith("/health"):
            return _FakeOmniRouteHttpResponse(health_ok_body, status=200)
        return _FakeOmniRouteHttpResponse(playground_only_body, status=200)

    monkeypatch.setattr(failover, "_gateway_open", _pg_mock_open)
    res_pg = failover.probe_bifrost_health("http://127.0.0.1:20129")
    assert res_pg["reachable"] is True
    assert res_pg["playground_only"] is True
    assert res_pg["healthy"] is False
    assert any("only_free_playground_providers_remaining" in w for w in res_pg["warnings"])

    fake_secret = "-".join(["sk", "synthetic", "REDACTED987654321"])

    def _err_open(_req: Any, *, timeout: float = 3.0) -> Any:
        raise urllib.error.URLError(f"refused with {fake_secret}")

    monkeypatch.setattr(failover, "_gateway_open", _err_open)
    res_err = failover.probe_bifrost_health("http://127.0.0.1:20129")
    assert res_err["reachable"] is False
    assert res_err["error"] == "connection_failed"
    assert fake_secret not in res_err["error"]


def test_select_sota_route_for_task_tier_quality_guards_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    _clear_gateway_env(monkeypatch)
    expected_primary = {
        "trading-engine": ("native-orca", "orca-native/claude-codex", "bifrost/anthropic-api"),
        "backtest-falsification": (
            "native-orca",
            "orca-native/codex-claude",
            "bifrost/openai-api",
        ),
        "live-protection": ("native-orca", "orca-native/claude", "bifrost/anthropic-api"),
        "adr-architecture": ("native-orca", "orca-native/claude-agy", "bifrost/anthropic-api"),
        "cross-family-eval": (
            "bifrost-gateway",
            "bifrost/cross-family-api",
            "bifrost/cross-family-api",
        ),
        "routine-eval": ("bifrost-gateway", "bifrost/ollama-vllm", "bifrost/ollama-vllm"),
    }
    forbidden_playground = {"aihorde", "duckduckgo-web", "cloudflare-playground"}

    for tier, (exp_plane, exp_primary, exp_gw_route) in expected_primary.items():
        policy = failover.select_sota_route_for_task_tier(tier)
        assert policy["tier"] == tier
        assert policy["primary_plane"] == exp_plane
        assert policy["primary_route"] == exp_primary
        assert policy["gateway_plane"] == "bifrost"
        assert policy["gateway_default_url"] == "http://127.0.0.1:20128"
        assert policy["gateway_route"] == exp_gw_route
        assert policy["routing_mode"] == "fill-first"
        assert policy["allow_playground_fallback"] is False
        assert policy["allow_consumer_oauth_proxy"] is False
        assert forbidden_playground.issubset(set(policy["forbidden_providers"]))
        all_routes = [
            policy["primary_route"],
            policy["gateway_route"],
            *policy["fallback_routes"],
        ]
        for route in all_routes:
            assert all(pg not in route for pg in forbidden_playground)

    copy_a = failover.select_sota_route_for_task_tier("trading-engine")
    copy_a["fallback_routes"].append("mutated")
    copy_b = failover.select_sota_route_for_task_tier("trading-engine")
    assert "mutated" not in copy_b["fallback_routes"]

    for bad_tier in (
        "",
        "   ",
        "Trading-Engine",
        "TRADING-ENGINE",
        "  trading-engine  ",
        "trading-engine ",
        "free-playground",
        "unknown-tier",
        "aihorde",
    ):
        with pytest.raises(ValueError):
            failover.select_sota_route_for_task_tier(bad_tier)
    with pytest.raises(ValueError):
        failover.select_sota_route_for_task_tier(cast(Any, None))


def test_cli_pre_reset_apply_and_human_summary_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import orca_account_failover as failover

    _clear_gateway_env(monkeypatch)
    monkeypatch.setattr(failover.time, "time", lambda: _FIXED_DEC_2026_NOW_MS / 1000.0)
    combined_payload = _build_claude_stale_and_exhausted_payload()
    codex_part = _build_codex_pre_reset_payload()["result"]
    combined_payload["result"]["codex"] = codex_part["codex"]
    combined_payload["result"]["rateLimits"]["codex"] = codex_part["rateLimits"]["codex"]
    combined_payload["result"]["rateLimits"]["inactiveCodexAccounts"] = codex_part["rateLimits"][
        "inactiveCodexAccounts"
    ]

    orca_calls: list[list[str]] = []
    probed_urls: list[str] = []

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        if args == ["account", "list"]:
            return combined_payload
        if args[:2] == ["account", "select"]:
            return {"ok": True}
        raise AssertionError(f"Unexpected orca args: {args}")

    def _fake_bifrost(url: str) -> dict[str, Any]:
        probed_urls.append(url)
        return {
            "gateway_kind": "bifrost",
            "base_url": url,
            "reachable": True,
            "health_endpoint_ok": True,
            "healthy": True,
            "total_models": 12,
            "combo_count": 0,
            "combos": [],
            "default_coding_combo_available": False,
            "provider_model_counts": {"ollama": 8, "openai": 4},
            "banked_anthropic_ready": False,
            "banked_openai_ready": True,
            "local_ollama_ready": True,
            "local_vllm_ready": False,
            "sota_combos_present": [],
            "noesis_combos_present": [],
            "playground_only": False,
            "warnings": ["banked_anthropic_provider_not_loaded: missing"],
            "latency_ms": 3.1,
            "error": None,
        }

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    monkeypatch.setattr(failover, "probe_bifrost_health", _fake_bifrost)

    manifest_out = tmp_path / "failover_report.json"
    rc = failover.main(
        [
            "--agent",
            "all",
            "--apply",
            "--manifest",
            str(manifest_out),
        ]
    )
    assert rc == 0
    assert probed_urls == ["http://127.0.0.1:20128"]
    assert ["account", "select", "--agent", "codex", "--account", "codex-soonest"] in orca_calls
    out = capsys.readouterr().out
    assert "strategy=pre-reset-drain" in out
    assert "[stale-token] claude:" in out
    assert "ab4272d8-stale" in out
    assert "f178506a-stale" in out
    assert "[pinned-workers-warning] codex:" in out
    assert "applied=True" in out
    assert "[gateway] kind=bifrost base=http://127.0.0.1:20128" in out
    assert "banked_anthropic=False" in out
    assert "local_ollama=True" in out
    assert "[gateway-warning] banked_anthropic_provider_not_loaded: missing" in out

    written = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert written["threshold_pct"] == 82.0
    assert written["strategy"] == "pre-reset-drain"
    assert len(written["stale_accounts"]) == 2
    assert written["reset_credits_total_available"] == 7
    assert written["pinned_workers_affected_agents"] == ["codex"]
    assert written["agents"]["codex"]["switched"] is True
    assert written["agents"]["codex"]["pinned_worker_warning"]["applied"] is True
    assert written["agents"]["claude"]["switched"] is False
    assert written["gateway"]["gateway_kind"] == "bifrost"
    assert written["omniroute"]["base_url"] == "http://127.0.0.1:20128"

    orca_calls.clear()
    rc_json = failover.main(
        [
            "--agent",
            "codex",
            "--strategy",
            "lowest-usage",
            "--no-gateway",
            "--json",
            "--manifest",
            "",
        ]
    )
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["strategy"] == "lowest-usage"
    assert parsed["agents"]["codex"]["needs_switch"] is False
    assert parsed["pinned_workers_affected_agents"] == []
    assert "gateway" not in parsed

    # Legacy CLI flags (--omniroute-url, --no-omniroute) remain accepted aliases.
    probed_urls.clear()
    rc_legacy_flag = failover.main(
        [
            "--agent",
            "codex",
            "--omniroute-url",
            "http://127.0.0.1:8081",
            "--json",
            "--manifest",
            "",
        ]
    )
    assert rc_legacy_flag == 0
    assert probed_urls == ["http://127.0.0.1:8081"]
    capsys.readouterr()

    rc_legacy_no = failover.main(["--agent", "codex", "--no-omniroute", "--json", "--manifest", ""])
    assert rc_legacy_no == 0
    assert "gateway" not in json.loads(capsys.readouterr().out)


def _start_loopback_http_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> tuple[http.server.ThreadingHTTPServer, str, threading.Thread]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return (server, f"http://127.0.0.1:{port}", thread)


def test_p1_1_finite_bounded_usage_and_monthly_bucket_saturation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    soon_ms = now_ms + 3_600_000
    bad_usages: list[tuple[str, dict[str, Any]]] = [
        ("neg", {"status": "ok", "weekly": {"usedPercent": -1.0, "resetsAt": soon_ms}}),
        ("over100", {"status": "ok", "weekly": {"usedPercent": 100.5, "resetsAt": soon_ms}}),
        ("nan", {"status": "ok", "weekly": {"usedPercent": float("nan"), "resetsAt": soon_ms}}),
        ("pinf", {"status": "ok", "weekly": {"usedPercent": float("inf"), "resetsAt": soon_ms}}),
        ("ninf", {"status": "ok", "weekly": {"usedPercent": float("-inf"), "resetsAt": soon_ms}}),
        ("bool_t", {"status": "ok", "weekly": {"usedPercent": True, "resetsAt": soon_ms}}),
        ("bool_f", {"status": "ok", "weekly": {"usedPercent": False, "resetsAt": soon_ms}}),
        ("str", {"status": "ok", "weekly": {"usedPercent": "15", "resetsAt": soon_ms}}),
        ("none", {"status": "ok", "weekly": {"usedPercent": None, "resetsAt": soon_ms}}),
        ("absent_pct", {"status": "ok", "weekly": {"resetsAt": soon_ms}}),
        ("empty_rl", {"status": "ok"}),
        (
            "mixed_nan_bucket",
            {
                "status": "ok",
                "weekly": {"usedPercent": 10, "resetsAt": soon_ms},
                "session": {"usedPercent": float("nan")},
            },
        ),
    ]

    for case_name, bad_rl in bad_usages:
        payload = {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "acc-active",
                    "accounts": [
                        {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p1"},
                        {"id": "acc-bad", "email": "bad@example.com", "providerAccountId": "p2"},
                    ],
                },
                "rateLimits": {
                    "codex": {
                        "status": "ok",
                        "weekly": {"usedPercent": 90, "resetsAt": now_ms + 86_400_000},
                    },
                    "inactiveCodexAccounts": [{"accountId": "acc-bad", "rateLimits": bad_rl}],
                },
            },
        }
        dec = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
        assert dec["healthy_alternates_count"] == 0, f"case {case_name} marked healthy"
        assert dec["recommended_target"] is None, f"case {case_name} selected invalid alt"

        # Under proactive drain with healthy active, invalid alternate must never trigger select.
        payload["result"]["rateLimits"]["codex"]["weekly"]["usedPercent"] = 10
        dec_drain = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
        assert dec_drain["needs_switch"] is False, f"case {case_name} triggered proactive drain"
        assert dec_drain["recommended_target"] is None

    # Verify apply=True does NOT invoke account select when only alternate has NaN usage.
    select_calls: list[list[str]] = []
    nan_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-active",
                "accounts": [
                    {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p1"},
                    {"id": "acc-nan", "email": "nan@example.com", "providerAccountId": "p2"},
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "weekly": {"usedPercent": 10, "resetsAt": now_ms + 86_400_000},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-nan",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": float("nan"), "resetsAt": soon_ms},
                        },
                    }
                ],
            },
        },
    }

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        if args == ["account", "list"]:
            return nan_payload
        select_calls.append(list(args))
        return {"ok": True}

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    rep = failover.run_failover_check(
        agents=["codex"],
        apply=True,
        probe_omniroute=False,
        now_ms=now_ms,
    )
    assert select_calls == []
    assert rep["agents"]["codex"]["switched"] is False

    # Monthly-only 100% bucket MUST count toward saturation (both active and alternate).
    monthly_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-monthly-full",
                "accounts": [
                    {
                        "id": "acc-monthly-full",
                        "email": "m1@example.com",
                        "providerAccountId": "m1",
                    },
                    {
                        "id": "acc-monthly-alt-full",
                        "email": "m2@example.com",
                        "providerAccountId": "m2",
                    },
                    {
                        "id": "acc-monthly-ok",
                        "email": "m3@example.com",
                        "providerAccountId": "m3",
                    },
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "monthly": {"usedPercent": 100, "resetsAt": soon_ms},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-monthly-alt-full",
                        "rateLimits": {
                            "status": "ok",
                            "monthly": {"usedPercent": 100, "resetsAt": now_ms + 600_000},
                        },
                    },
                    {
                        "accountId": "acc-monthly-ok",
                        "rateLimits": {
                            "status": "ok",
                            "monthly": {"usedPercent": 20, "resetsAt": now_ms + 7_200_000},
                        },
                    },
                ],
            },
        },
    }
    dec_monthly = failover.evaluate_agent_failover(monthly_payload, "codex", now_ms=now_ms)
    assert dec_monthly["needs_switch"] is True
    assert dec_monthly["switch_reason"] == "watermark_threshold"
    assert dec_monthly["active_monthly_used_pct"] == 100.0
    assert dec_monthly["healthy_alternates_count"] == 1
    assert dec_monthly["recommended_target"] == "acc-monthly-ok"


def test_p1_2_single_clock_future_reset_windows_and_snapshot_staleness() -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    yesterday_ms = now_ms - 86_400_000
    soon_future_ms = now_ms + 7_200_000
    later_future_ms = now_ms + 86_400_000
    thirty_days_ago_ms = now_ms - 30 * 86_400_000
    fresh_ms = now_ms - 300_000

    # Expired past reset MUST NEVER beat a trustworthy future reset window.
    payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-later",
                "accounts": [
                    {"id": "acc-later", "email": "later@example.com", "providerAccountId": "p1"},
                    {"id": "acc-past", "email": "past@example.com", "providerAccountId": "p2"},
                    {"id": "acc-soon", "email": "soon@example.com", "providerAccountId": "p3"},
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "updatedAt": fresh_ms,
                    "weekly": {"usedPercent": 10, "resetsAt": later_future_ms},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-past",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": fresh_ms,
                            "weekly": {"usedPercent": 5, "resetsAt": yesterday_ms},
                        },
                    },
                    {
                        "accountId": "acc-soon",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": fresh_ms,
                            "weekly": {"usedPercent": 40, "resetsAt": soon_future_ms},
                        },
                    },
                ],
            },
        },
    }
    dec = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
    assert dec["evaluated_at_ms"] == now_ms
    assert dec["needs_switch"] is True
    assert dec["switch_reason"] == "pre_reset_drain"
    assert dec["recommended_target"] == "acc-soon"

    # If the only alternate has an expired reset window, proactive drain MUST NOT trigger.
    payload["result"]["codex"]["accounts"] = [
        acc for acc in payload["result"]["codex"]["accounts"] if acc["id"] != "acc-soon"
    ]
    dec_past_only = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
    assert dec_past_only["needs_switch"] is False
    assert dec_past_only["recommended_target"] is None
    assert dec_past_only["needs_refresh"] is True

    # 30-day-old stale updatedAt on alternate marks it stale/ineligible and needing refresh.
    stale_alt_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-active",
                "accounts": [
                    {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p1"},
                    {"id": "acc-stale", "email": "stale@example.com", "providerAccountId": "p2"},
                    {"id": "acc-bad-ts", "email": "badts@example.com", "providerAccountId": "p3"},
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "updatedAt": fresh_ms,
                    "weekly": {"usedPercent": 90, "resetsAt": later_future_ms},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-stale",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": thirty_days_ago_ms,
                            "weekly": {"usedPercent": 5, "resetsAt": soon_future_ms},
                        },
                    },
                    {
                        "accountId": "acc-bad-ts",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": float("nan"),
                            "weekly": {"usedPercent": 5, "resetsAt": soon_future_ms},
                        },
                    },
                ],
            },
        },
    }
    dec_stale = failover.evaluate_agent_failover(stale_alt_payload, "codex", now_ms=now_ms)
    assert dec_stale["healthy_alternates_count"] == 0
    assert dec_stale["recommended_target"] is None
    assert dec_stale["needs_refresh"] is True
    assert dec_stale["stale_snapshots_count"] == 2

    # 30-day-old stale active snapshot withholds watermark mutation until refreshed.
    stale_active_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-active",
                "accounts": [
                    {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p1"},
                    {"id": "acc-fresh", "email": "fresh@example.com", "providerAccountId": "p2"},
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "updatedAt": thirty_days_ago_ms,
                    "weekly": {"usedPercent": 92, "resetsAt": later_future_ms},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-fresh",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": fresh_ms,
                            "weekly": {"usedPercent": 10, "resetsAt": soon_future_ms},
                        },
                    }
                ],
            },
        },
    }
    dec_stale_act = failover.evaluate_agent_failover(stale_active_payload, "codex", now_ms=now_ms)
    assert dec_stale_act["needs_refresh"] is True
    assert dec_stale_act["needs_switch"] is False
    assert dec_stale_act["recommended_target"] is None


def test_p1_3_reconcile_account_and_rate_limit_health_and_delegated_refresh() -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    soon_ms = now_ms + 3_600_000

    # Contradictory alternates (status="ok" + failureKind / error / needs_reauth / bad authStatus)
    # MUST all be rejected in favor of the genuinely healthy alternate.
    contradictory_payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-active",
                "accounts": [
                    {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p0"},
                    {"id": "alt-fk", "email": "fk@example.com", "providerAccountId": "p1"},
                    {"id": "alt-err", "email": "err@example.com", "providerAccountId": "p2"},
                    {
                        "id": "alt-reauth",
                        "email": "reauth@example.com",
                        "providerAccountId": "p3",
                        "needs_reauth": True,
                    },
                    {
                        "id": "alt-auth-status",
                        "email": "authst@example.com",
                        "providerAccountId": "p4",
                        "authStatus": "expired",
                    },
                    {
                        "id": "alt-delegated",
                        "email": "del@example.com",
                        "providerAccountId": "p5",
                    },
                    {"id": "alt-clean", "email": "clean@example.com", "providerAccountId": "p6"},
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "error",
                    "usageMetadata": {"failureKind": "delegated-refresh-required"},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "alt-fk",
                        "rateLimits": {
                            "status": "ok",
                            "usageMetadata": {"failureKind": "stale-token"},
                            "weekly": {"usedPercent": 1, "resetsAt": soon_ms},
                        },
                    },
                    {
                        "accountId": "alt-err",
                        "rateLimits": {
                            "status": "ok",
                            "error": "token verification failed",
                            "weekly": {"usedPercent": 1, "resetsAt": soon_ms},
                        },
                    },
                    {
                        "accountId": "alt-reauth",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 1, "resetsAt": soon_ms},
                        },
                    },
                    {
                        "accountId": "alt-auth-status",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 1, "resetsAt": soon_ms},
                        },
                    },
                    {
                        "accountId": "alt-delegated",
                        "rateLimits": {
                            "status": "error",
                            "usageMetadata": {"failureKind": "delegated-refresh-required"},
                        },
                    },
                    {
                        "accountId": "alt-clean",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 22, "resetsAt": now_ms + 7_200_000},
                        },
                    },
                ],
            },
        },
    }
    dec = failover.evaluate_agent_failover(contradictory_payload, "codex", now_ms=now_ms)
    assert dec["needs_switch"] is True
    assert dec["switch_reason"] == "delegated_refresh_required"
    assert dec["recommended_target"] == "alt-clean"
    assert dec["healthy_alternates_count"] == 1

    stale_by_id = {entry["account_id"]: entry for entry in dec["stale_accounts"]}
    assert "acc-active" in stale_by_id
    assert stale_by_id["acc-active"]["failure_kind"] == "delegated-refresh-required"
    assert stale_by_id["acc-active"]["recovery_action"] == "codex_cli_refresh_or_reauth"
    assert "alt-fk" in stale_by_id
    assert "alt-reauth" in stale_by_id
    assert "alt-auth-status" in stale_by_id
    assert "alt-delegated" in stale_by_id
    assert "alt-clean" not in stale_by_id


def test_p1_4_loopback_probe_refuses_redirects_and_disables_env_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    # Verify opener explicitly disables proxies (no active ProxyHandler) and installs
    # _NoRedirectHandler.
    opener = failover._build_omniroute_opener()
    opener_handlers: list[Any] = list(getattr(opener, "handlers", []))
    proxy_handlers = [h for h in opener_handlers if isinstance(h, urllib.request.ProxyHandler)]
    assert all(h.proxies == {} for h in proxy_handlers)
    assert not any(getattr(h, "proxies", None) for h in opener_handlers)
    redirect_handlers = [
        h for h in opener_handlers if isinstance(h, urllib.request.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    assert isinstance(redirect_handlers[0], failover._NoRedirectHandler)

    def _make_redirect_handler(
        status_code: int, req_log: list[str]
    ) -> type[http.server.BaseHTTPRequestHandler]:
        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                req_log.append(self.path)
                self.send_response(status_code)
                self.send_header("Location", "http://192.0.2.1/off-loopback-canary")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return None

        return _RedirectHandler

    # Real loopback server returning 301/302/303/307/308 with off-loopback Location.
    for redirect_code in (301, 302, 303, 307, 308):
        seen_requests: list[str] = []
        srv, base_url, thread = _start_loopback_http_server(
            _make_redirect_handler(redirect_code, seen_requests)
        )
        try:
            res = failover.probe_omniroute_health(base_url, timeout_s=2.0)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)

        assert len(seen_requests) == 1, f"status {redirect_code} followed redirect"
        assert res["reachable"] is True
        assert res["healthy"] is False
        assert res["http_status"] == redirect_code
        assert res["error"] == "redirect_refused"
        serialized = json.dumps(res)
        assert "192.0.2.1" not in serialized
        assert "off-loopback-canary" not in serialized

    # Verify env proxies (HTTP_PROXY/http_proxy/ALL_PROXY) are ignored on real loopback probe.
    ok_payload = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": "anthropic/claude-opus", "owned_by": "anthropic"},
            ],
        }
    ).encode("utf-8")

    class _OkHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ok_payload)))
            self.end_headers()
            self.wfile.write(ok_payload)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    srv_ok, base_ok, thread_ok = _start_loopback_http_server(_OkHandler)
    try:
        res_ok = failover.probe_omniroute_health(base_ok, timeout_s=2.0)
    finally:
        srv_ok.shutdown()
        srv_ok.server_close()
        thread_ok.join(timeout=2.0)

    assert res_ok["reachable"] is True
    assert res_ok["healthy"] is True
    assert res_ok["http_status"] == 200


def test_p1_5_refused_url_components_and_zero_raw_url_echo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import orca_account_failover as failover

    def _forbid_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network I/O must not occur for refused URLs")

    monkeypatch.setattr(failover.urllib.request, "urlopen", _forbid_open)
    monkeypatch.setattr(failover, "_gateway_open", _forbid_open)
    monkeypatch.setattr(failover, "_omniroute_open", _forbid_open)

    canary_user = "_".join(["usr", "canary", "9911"])
    canary_cred_val = "_".join(["val", "canary", "8822"])
    canary_q = "_".join(["q", "canary", "7733"])
    canary_frag = "_".join(["frag", "canary", "6644"])
    refused_cases = [
        (f"http://{canary_user}:{canary_cred_val}@127.0.0.1:20128", "refused_url_components"),
        (f"http://127.0.0.1:20128?api_key={canary_q}", "refused_url_components"),
        (f"http://127.0.0.1:20128#{canary_frag}", "refused_url_components"),
        (f"http://127.0.0.1:20128/secret/{canary_q}", "refused_url_components"),
        (f"https://evil.example:20128?k={canary_q}", "refused_url_components"),
        ("https://remote-secret-host.example:20128", "non_loopback_base_url_refused"),
        ("file:///etc/passwd", "non_loopback_base_url_refused"),
    ]
    for raw_url, expected_err in refused_cases:
        res = failover.probe_omniroute_health(raw_url)
        assert res["reachable"] is False
        assert res["healthy"] is False
        assert res["base_url"] == "<refused>"
        assert res["error"] == expected_err
        dumped = json.dumps(res)
        for canary in (canary_user, canary_cred_val, canary_q, canary_frag, "remote-secret-host"):
            assert canary not in dumped

    # Verify CLI (both human and JSON) and written manifest never echo refused raw URL.
    monkeypatch.setattr(
        failover,
        "_run_orca_json",
        lambda _args: {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "c1",
                    "accounts": [{"id": "c1", "email": "ok@example.com"}],
                },
                "rateLimits": {"codex": {"status": "ok", "weekly": {"usedPercent": 10}}},
            },
        },
    )
    bad_cli_url = (
        f"http://{canary_user}:{canary_cred_val}@127.0.0.1:20128?api_key={canary_q}#{canary_frag}"
    )
    manifest_file = tmp_path / "refused_url_manifest.json"
    rc_human = failover.main(
        ["--agent", "codex", "--omniroute-url", bad_cli_url, "--manifest", str(manifest_file)]
    )
    assert rc_human == 0
    human_out = capsys.readouterr().out
    manifest_text = manifest_file.read_text(encoding="utf-8")

    rc_json = failover.main(
        ["--agent", "codex", "--omniroute-url", bad_cli_url, "--json", "--manifest", ""]
    )
    assert rc_json == 0
    json_out = capsys.readouterr().out

    for output_blob in (human_out, json_out, manifest_text):
        assert "<refused>" in output_blob
        for canary in (canary_user, canary_cred_val, canary_q, canary_frag):
            assert canary not in output_blob


def test_p1_6_zero_untrusted_reset_description_and_catalog_canary_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import orca_account_failover as failover

    email_canary = "canary.leak@secret-domain.example"
    key_canary = "-".join(["sk", "synthetic", "CANARY9988776655"])
    lower_key_canary = "-".join(["sk", "synthetic", "canary9988776655"])
    reset_ts_ms = 1_800_003_600_000

    payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "c1",
                "accounts": [{"id": "c1", "email": "safe@example.com", "providerAccountId": "p1"}],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "weekly": {
                        "usedPercent": 20,
                        "resetsAt": reset_ts_ms,
                        "resetDescription": f"Resets soon {email_canary} {key_canary}",
                    },
                }
            },
        },
    }
    catalog_body = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "noesis/coding-sota", "owned_by": "combo"},
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": f"noesis/{lower_key_canary}", "owned_by": "combo"},
                {"id": f"auto/evil-{key_canary}", "owned_by": "combo"},
                {"id": "anthropic/claude-opus", "owned_by": "anthropic"},
                {"id": "weird/model", "owned_by": f"bad_owner_{key_canary}"},
            ],
        }
    ).encode("utf-8")

    _clear_gateway_env(monkeypatch)
    monkeypatch.setattr(failover.time, "time", lambda: 1_800_000_000.0)
    monkeypatch.setattr(failover, "_run_orca_json", lambda _args: payload)
    health_ok_body = json.dumps({"status": "ok"}).encode("utf-8")

    def _p1_6_mock_open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
        if req.full_url.endswith("/health"):
            return _FakeOmniRouteHttpResponse(health_ok_body, status=200)
        return _FakeOmniRouteHttpResponse(catalog_body, status=200)

    monkeypatch.setattr(failover, "_gateway_open", _p1_6_mock_open)

    manifest_path = tmp_path / "p1_6_manifest.json"
    rc_human = failover.main(["--agent", "codex", "--manifest", str(manifest_path)])
    assert rc_human == 0
    human_out = capsys.readouterr().out
    manifest_text = manifest_path.read_text(encoding="utf-8")

    rc_json = failover.main(["--agent", "codex", "--json", "--manifest", ""])
    assert rc_json == 0
    json_out = capsys.readouterr().out
    parsed = json.loads(json_out)

    expected_iso = failover._format_utc_ms(reset_ts_ms)
    assert parsed["agents"]["codex"]["active_resets_at_utc"] == expected_iso
    assert parsed["agents"]["codex"]["active_reset_description"] == expected_iso
    assert parsed["omniroute"]["combos"] == ["noesis/coding-sota"]
    assert parsed["omniroute"]["sota_combos_present"] == ["noesis/coding-sota"]
    assert parsed["omniroute"]["rejected_combo_ids_count"] == 3
    assert parsed["omniroute"]["provider_model_counts"].get("invalid_owner") == 1

    for blob in (human_out, json_out, manifest_text):
        for canary in (email_canary, key_canary, lower_key_canary, "secret-domain.example"):
            assert canary not in blob


def test_p1_7_strip_child_stderr_and_http_error_headers_from_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import orca_account_failover as failover

    bearer_canary = "_".join(["opaque", "bearer", "val", "4455"])
    apikey_canary = "_".join(["opaque", "xapi", "val", "6677"])
    cookie_canary = "_".join(["opaque", "sess", "val", "8899"])
    header_leak_blob = (
        f"Authorization: Bearer {bearer_canary}\n"
        f"X-API-Key: {apikey_canary}\n"
        f"Cookie: session={cookie_canary}"
    )

    fake_cli = Path(sys.executable)
    monkeypatch.setattr(failover, "_resolve_orca_executable", lambda: str(fake_cli))
    monkeypatch.setattr(
        failover.subprocess,
        "run",
        lambda cmd, *_a, **_kw: subprocess.CompletedProcess(
            args=cmd, returncode=7, stdout="", stderr=header_leak_blob
        ),
    )
    rc_err = failover.main(["--agent", "codex", "--no-omniroute", "--manifest", ""])
    assert rc_err == 1
    captured = capsys.readouterr()
    assert "ORCA_ACCOUNT_FAILOVER_ERR: orca_cli_failed exit_code=7" in captured.err
    for canary in (bearer_canary, apikey_canary, cookie_canary, "Authorization", "X-API-Key"):
        assert canary not in captured.err
        assert canary not in captured.out

    # Real loopback HTTP 401/500 with sensitive headers in response body must not leak.
    class _AuthErrHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = header_leak_blob.encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv, base_url, thread = _start_loopback_http_server(_AuthErrHandler)
    try:
        res_401 = failover.probe_omniroute_health(base_url, timeout_s=2.0)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    assert res_401["reachable"] is True
    assert res_401["healthy"] is False
    assert res_401["http_status"] == 401
    assert res_401["error"] == "http_status_401"
    dumped = json.dumps(res_401)
    for canary in (bearer_canary, apikey_canary, cookie_canary, "Authorization", "X-API-Key"):
        assert canary not in dumped


def test_p1_8_verified_paid_provider_and_conflicting_owner_model_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    def _probe_with(data_rows: list[Any]) -> dict[str, Any]:
        body = json.dumps({"object": "list", "data": data_rows}).encode("utf-8")
        monkeypatch.setattr(
            failover,
            "_gateway_open",
            lambda _req, *, timeout=3.0: _FakeOmniRouteHttpResponse(body, status=200),
        )
        return failover.probe_omniroute_health("http://127.0.0.1:20128")

    # 1. Combo-only catalog (no backing provider) MUST be unhealthy.
    combo_only = _probe_with([{"id": "auto/best-free", "owned_by": "combo"}])
    assert combo_only["healthy"] is False
    assert combo_only["verified_paid_providers"] == []
    assert combo_only["availability_scope"] == "catalog_only"
    assert any("no_verified_paid_provider" in w for w in combo_only["warnings"])

    # 2. Free provider + combo + empty dict {} MUST stay unhealthy and ignore empty dict.
    free_plus_empty = _probe_with(
        [
            {"id": "auto/best-free", "owned_by": "combo"},
            {"id": "aihorde/2DN", "owned_by": "aihorde"},
            {},
        ]
    )
    assert free_plus_empty["healthy"] is False
    assert free_plus_empty["playground_only"] is True
    assert free_plus_empty["invalid_model_rows"] == 1
    assert free_plus_empty["total_models"] == 2

    # 3. Conflicting free-owned rows with paid-looking model IDs MUST be rejected.
    conflicting = _probe_with(
        [
            {"id": "auto/best-coding", "owned_by": "combo"},
            {"id": "anthropic/claude-opus-4-6", "owned_by": "aihorde"},
            {"id": "openai/gpt-5.4", "owned_by": "duckduckgo-web"},
            {"id": "codex/gpt-5.4", "owned_by": "cloudflare-playground"},
        ]
    )
    assert conflicting["healthy"] is False
    assert conflicting["conflicting_model_rows"] == 3
    assert conflicting["banked_anthropic_ready"] is False
    assert conflicting["banked_openai_ready"] is False
    assert conflicting["verified_paid_providers"] == []
    assert any("conflicting_model_rows_rejected" in w for w in conflicting["warnings"])


def test_p1_9_strict_finite_json_and_catalog_shape_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    def _probe_raw(raw_bytes: bytes) -> dict[str, Any]:
        monkeypatch.setattr(
            failover,
            "_gateway_open",
            lambda _req, *, timeout=3.0: _FakeOmniRouteHttpResponse(raw_bytes, status=200),
        )
        return failover.probe_omniroute_health("http://127.0.0.1:20128")

    # Non-finite JSON constants (NaN / Infinity / -Infinity) rejected cleanly.
    for bad_json in (
        b'{"object":"list","data":[{"id":NaN,"owned_by":"anthropic"}]}',
        b'{"object":"list","data":[{"id":"anthropic/m","score":Infinity}]}',
        b'{"object":"list","data":[{"id":"anthropic/m","score":-Infinity}]}',
    ):
        res_nf = _probe_raw(bad_json)
        assert res_nf["reachable"] is True
        assert res_nf["healthy"] is False
        assert res_nf["error"] == "invalid_json_non_finite"

    # Object-valued data: {}, missing data, and non-dict top-level rejected cleanly.
    for bad_shape in (
        b'{"object":"list","data":{}}',
        b'{"object":"list"}',
        b'[{"id":"auto/best-coding","owned_by":"combo"}]',
    ):
        res_shape = _probe_raw(bad_shape)
        assert res_shape["reachable"] is True
        assert res_shape["healthy"] is False
        assert res_shape["error"] == "invalid_catalog_shape"

    # Non-dict and empty-dict rows excluded from total_models and counted in invalid_model_rows.
    mixed_rows = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "auto/best-coding", "owned_by": "combo"},
                {"id": "anthropic/claude-opus", "owned_by": "anthropic"},
                {},
                "not-a-dict",
                123,
                {"id": "", "owned_by": "openai"},
                {"id": 456, "owned_by": "openai"},
            ],
        }
    ).encode("utf-8")
    res_mixed = _probe_raw(mixed_rows)
    assert res_mixed["healthy"] is True
    assert res_mixed["total_models"] == 2
    assert res_mixed["invalid_model_rows"] == 5
    assert res_mixed["banked_anthropic_ready"] is True
    assert res_mixed["banked_openai_ready"] is False


def test_p1_10_strict_reset_credits_and_extra_usage_boolean_validation() -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    payload = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-malformed",
                "accounts": [
                    {"id": "acc-malformed", "email": "m@example.com", "providerAccountId": "p1"},
                    {"id": "acc-valid", "email": "v@example.com", "providerAccountId": "p2"},
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "weekly": {"usedPercent": 15, "resetsAt": now_ms + 86_400_000},
                    "rateLimitResetCredits": {
                        "availableCount": "not-a-number",
                        "totalEarnedCount": float("inf"),
                        "nextExpiresAt": "bad-date",
                    },
                    "extraUsage": {
                        "enabled": "false",
                        "unlimited": "true",
                        "balance": float("nan"),
                        "spent": -5,
                    },
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-valid",
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 20, "resetsAt": now_ms + 172_800_000},
                            "rateLimitResetCredits": {
                                "availableCount": 3,
                                "totalEarnedCount": 5,
                                "nextExpiresAt": now_ms + 90_000_000,
                            },
                            "extraUsage": {
                                "enabled": False,
                                "unlimited": False,
                                "balance": 100.0,
                                "unit": "credits",
                            },
                        },
                    }
                ],
            },
        },
    }
    dec = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
    malformed_cand = next(c for c in dec["candidates"] if c["account_id"] == "acc-malformed")

    # Credits: malformed fields emit typed diagnostics, NOT coerced to 0, excluded from aggregate.
    credits_cand = malformed_cand["rate_limit_reset_credits"]
    assert credits_cand["valid"] is False
    assert credits_cand["available_count"] is None
    assert credits_cand["total_earned_count"] is None
    assert set(credits_cand["invalid_fields"]) >= {
        "availableCount",
        "totalEarnedCount",
        "nextExpiresAt",
    }
    credits_sum = dec["reset_credits_summary"]
    assert credits_sum["total_available_count"] == 3
    assert credits_sum["accounts_with_credits"] == 1
    assert len(credits_sum["by_account"]) == 1
    assert credits_sum["invalid_accounts_count"] == 1
    assert credits_sum["invalid_accounts"][0]["account_id"] == "acc-malformed"

    # Extra usage: string "false" NEVER enables extraUsage; excluded from aggregates.
    extra_cand = malformed_cand["extra_usage"]
    assert extra_cand["valid"] is False
    assert extra_cand["enabled"] is None
    assert extra_cand["unlimited"] is None
    assert set(extra_cand["invalid_fields"]) >= {"enabled", "unlimited", "balance", "spent"}
    extra_sum = dec["extra_usage_summary"]
    assert extra_sum["enabled_accounts_count"] == 0
    assert extra_sum["accounts_reporting"] == 1
    assert extra_sum["invalid_accounts_count"] == 1
    assert extra_sum["invalid_accounts"][0]["account_id"] == "acc-malformed"


def test_p2_1_to_5_size_cap_http_status_ipv6_v1_cache_and_strict_tiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    # P2-1: Real loopback response padded > 2 MiB fails cleanly with response_too_large.
    oversized_body = (
        b'{"object":"list","data":[{"id":"auto/best-coding","owned_by":"combo"}],'
        b'"pad":"' + (b"x" * (failover.MAX_OMNIROUTE_RESPONSE_BYTES + 1024)) + b'"}'
    )

    class _LargeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(oversized_body)))
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(oversized_body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv_lg, url_lg, thread_lg = _start_loopback_http_server(_LargeHandler)
    try:
        res_lg = failover.probe_omniroute_health(url_lg, timeout_s=3.0)
    finally:
        srv_lg.shutdown()
        srv_lg.server_close()
        thread_lg.join(timeout=2.0)
    assert res_lg["reachable"] is True
    assert res_lg["healthy"] is False
    assert res_lg["error"] == "response_too_large"

    def _make_status_handler(status_code: int) -> type[http.server.BaseHTTPRequestHandler]:
        class _ErrStatusHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(status_code)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return None

        return _ErrStatusHandler

    # P2-2: Real loopback HTTP 401/403/500 report reachable=True, healthy=False, http_status=code.
    for err_code in (401, 403, 500):
        srv_e, url_e, thread_e = _start_loopback_http_server(_make_status_handler(err_code))
        try:
            res_e = failover.probe_omniroute_health(url_e, timeout_s=2.0)
        finally:
            srv_e.shutdown()
            srv_e.server_close()
            thread_e.join(timeout=2.0)
        assert res_e["reachable"] is True
        assert res_e["healthy"] is False
        assert res_e["http_status"] == err_code
        assert res_e["error"] == f"http_status_{err_code}"

    # P2-3: Malformed bracketed IPv6 and bad/out-of-range ports fail inside controlled boundary
    # without aborting run_failover_check.
    for bad_url in (
        "http://[::1",
        "http://[::1]:bad",
        "http://[::1]:",
        "http://127.0.0.1:abc",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:",
    ):
        res_bad = failover.probe_omniroute_health(bad_url)
        assert res_bad["reachable"] is False
        assert res_bad["healthy"] is False
        assert res_bad["base_url"] == "<refused>"
        assert res_bad["error"] == "invalid_base_url"

    monkeypatch.setattr(
        failover,
        "_run_orca_json",
        lambda _args: {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "c1",
                    "accounts": [{"id": "c1", "email": "ok@example.com"}],
                },
                "rateLimits": {"codex": {"status": "ok", "weekly": {"usedPercent": 10}}},
            },
        },
    )
    rep_ipv6_bad = failover.run_failover_check(
        agents=["codex"],
        probe_omniroute=True,
        omniroute_base_url="http://[::1",
    )
    assert rep_ipv6_bad["agents"]["codex"]["active_account_id"] == "c1"
    assert rep_ipv6_bad["omniroute"]["error"] == "invalid_base_url"
    assert rep_ipv6_bad["omniroute"]["base_url"] == "<refused>"

    # P2-4: Legacy v1 cache replay preserves 95.0% threshold & labels absent strategy legacy.
    legacy_manifest = tmp_path / "legacy_v1_manifest.json"
    legacy_manifest.write_text(
        json.dumps(
            {
                "schema_version": "tier0.orca-account-failover.v1",
                "generated_at_utc": "2026-04-01T00:00:00+00:00",
                "threshold_pct": 95.0,
                "include_fable": True,
                "agents": {
                    "codex": {
                        "agent": "codex",
                        "active_account_id": "legacy-acc",
                        "active_status": "ok",
                        "needs_switch": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def _missing_orca(_args: list[str]) -> dict[str, Any]:
        raise FileNotFoundError("orca-ide not found")

    monkeypatch.setattr(failover, "_run_orca_json", _missing_orca)
    replayed = failover.run_failover_check(
        agents=["codex"],
        apply=False,
        manifest_path=legacy_manifest,
        probe_omniroute=False,
    )
    assert replayed["source"] == "cached_manifest_readonly"
    assert replayed["threshold_pct"] == 95.0
    assert replayed["strategy"] == "legacy"
    assert replayed["include_fable"] is True

    # P2-5: Strict canonical lowercase tier spelling contract.
    assert failover.select_sota_route_for_task_tier("trading-engine")["tier"] == "trading-engine"
    for rejected_tier in (
        "Trading-Engine",
        "trading-engine ",
        " trading-engine",
        "LIVE-PROTECTION",
    ):
        with pytest.raises(ValueError):
            failover.select_sota_route_for_task_tier(rejected_tier)


def test_bifrost_20129_health_and_models_loopback_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_gateway_env(monkeypatch)
    fresh_unset = _load_script_module(
        "orca_account_failover_unset_env", "scripts/orca_account_failover.py"
    )
    assert fresh_unset.DEFAULT_BIFROST_BASE_URL == "http://127.0.0.1:20128"
    assert fresh_unset.DEFAULT_GATEWAY_BASE_URL == "http://127.0.0.1:20128"
    assert fresh_unset.DEFAULT_OMNIROUTE_BASE_URL == "http://127.0.0.1:20128"
    assert fresh_unset._resolve_default_gateway_base_url() == "http://127.0.0.1:20128"

    from scripts import orca_account_failover as failover

    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:20128"

    # Supported env overrides: BIFROST_BASE_URL and legacy OMNIROUTE_BASE_URL fallback.
    monkeypatch.setenv("BIFROST_BASE_URL", "http://127.0.0.1:8123")
    fresh_bifrost_env = _load_script_module(
        "orca_account_failover_bifrost_env", "scripts/orca_account_failover.py"
    )
    assert fresh_bifrost_env.DEFAULT_BIFROST_BASE_URL == "http://127.0.0.1:8123"
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:8123"
    assert (
        failover.select_sota_route_for_task_tier("trading-engine")["gateway_default_url"]
        == "http://127.0.0.1:8123"
    )

    _clear_gateway_env(monkeypatch)
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "http://127.0.0.1:8123")
    fresh_omni_env = _load_script_module(
        "orca_account_failover_omni_env", "scripts/orca_account_failover.py"
    )
    assert fresh_omni_env.DEFAULT_BIFROST_BASE_URL == "http://127.0.0.1:8123"
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:8123"
    assert (
        failover.select_sota_route_for_task_tier("trading-engine")["gateway_default_url"]
        == "http://127.0.0.1:8123"
    )
    _clear_gateway_env(monkeypatch)

    # 1. Healthy Bifrost loopback server serving /health and /v1/models (API-key + Ollama/vLLM).
    seen_ok: list[str] = []
    ok_health = json.dumps({"status": "ok"}).encode("utf-8")
    ok_models = json.dumps(
        {
            "object": "list",
            "data": [
                {"id": "anthropic/claude-opus-4-6", "owned_by": "anthropic"},
                {"id": "openai/gpt-5.4", "owned_by": "openai"},
                {"id": "ollama/qwen3-coder", "owned_by": "ollama"},
                {"id": "vllm/deepseek-r1", "owned_by": "vllm"},
            ],
        }
    ).encode("utf-8")

    class _BifrostOkHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_ok.append(self.path)
            body = ok_health if self.path == "/health" else ok_models
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv, base_url, thread = _start_loopback_http_server(_BifrostOkHandler)
    try:
        res_ok = failover.probe_bifrost_health(base_url, timeout_s=2.0)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    assert seen_ok == ["/health", "/v1/models"]
    assert res_ok["gateway_kind"] == "bifrost"
    assert res_ok["reachable"] is True
    assert res_ok["health_endpoint_ok"] is True
    assert res_ok["health_http_status"] == 200
    assert res_ok["healthy"] is True
    assert res_ok["consumer_oauth_proxying_allowed"] is False
    assert res_ok["banked_anthropic_ready"] is True
    assert res_ok["banked_openai_ready"] is True
    assert res_ok["local_ollama_ready"] is True
    assert res_ok["local_vllm_ready"] is True
    assert res_ok["warnings"] == []

    # 2. Unhealthy /health JSON fails closed even when /v1/models has valid providers.
    bad_health = json.dumps({"status": "unhealthy"}).encode("utf-8")

    class _BifrostUnhealthyHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = bad_health if self.path == "/health" else ok_models
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv_u, url_u, thread_u = _start_loopback_http_server(_BifrostUnhealthyHandler)
    try:
        res_u = failover.probe_gateway_health(url_u, timeout_s=2.0)
    finally:
        srv_u.shutdown()
        srv_u.server_close()
        thread_u.join(timeout=2.0)

    assert res_u["reachable"] is True
    assert res_u["health_endpoint_ok"] is False
    assert res_u["healthy"] is False
    assert any("gateway_health_endpoint_unhealthy" in w for w in res_u["warnings"])

    # 3. Redirect on /health is refused immediately with zero follow-up and zero /v1/models hit.
    seen_redir: list[str] = []

    class _BifrostRedirHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_redir.append(self.path)
            self.send_response(302)
            self.send_header("Location", "http://192.0.2.99/bifrost-redirect-canary")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv_r, url_r, thread_r = _start_loopback_http_server(_BifrostRedirHandler)
    try:
        res_r = failover.probe_bifrost_health(url_r, timeout_s=2.0)
    finally:
        srv_r.shutdown()
        srv_r.server_close()
        thread_r.join(timeout=2.0)

    assert seen_redir == ["/health"]
    assert res_r["reachable"] is True
    assert res_r["healthy"] is False
    assert res_r["http_status"] == 302
    assert res_r["error"] == "redirect_refused"
    assert "bifrost-redirect-canary" not in json.dumps(res_r)

    # 4. Non-finite JSON on /health is rejected cleanly.
    class _BifrostNanHealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b'{"status":"ok","uptime":NaN}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv_n, url_n, thread_n = _start_loopback_http_server(_BifrostNanHealthHandler)
    try:
        res_n = failover.probe_bifrost_health(url_n, timeout_s=2.0)
    finally:
        srv_n.shutdown()
        srv_n.server_close()
        thread_n.join(timeout=2.0)

    assert res_n["reachable"] is True
    assert res_n["healthy"] is False
    assert res_n["error"] == "invalid_json_non_finite"


def test_r3_p1_1_weekly_missing_usage_with_monthly_usage_never_wins_proactive_drain() -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    near_reset_ms = now_ms + 1_800_000
    later_reset_ms = now_ms + 86_400_000

    for case_name, weekly_bucket in (
        ("absent_used_percent", {"resetsAt": near_reset_ms}),
        ("none_used_percent", {"usedPercent": None, "resetsAt": near_reset_ms}),
        ("nan_used_percent", {"usedPercent": float("nan"), "resetsAt": near_reset_ms}),
    ):
        payload = {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "acc-active",
                    "accounts": [
                        {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p1"},
                        {"id": "acc-alt", "email": "alt@example.com", "providerAccountId": "p2"},
                    ],
                },
                "rateLimits": {
                    "codex": {
                        "status": "ok",
                        "weekly": {"usedPercent": 15, "resetsAt": later_reset_ms},
                    },
                    "inactiveCodexAccounts": [
                        {
                            "accountId": "acc-alt",
                            "rateLimits": {
                                "status": "ok",
                                "weekly": weekly_bucket,
                                "monthly": {"usedPercent": 1},
                            },
                        }
                    ],
                },
            },
        }
        dec = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
        alt_cand = next(c for c in dec["candidates"] if c["account_id"] == "acc-alt")
        assert alt_cand["future_resets_at_ms"] is None, f"{case_name} leaked weekly resetsAt"
        assert alt_cand["reset_bucket"] is None, f"{case_name} accepted weekly reset_bucket"
        assert alt_cand["healthy"] is False, f"{case_name} marked incomplete weekly bucket healthy"
        assert dec["healthy_alternates_count"] == 0, f"{case_name} counted unhealthy alt"
        assert dec["needs_switch"] is False, f"{case_name} triggered proactive drain"
        assert dec["recommended_target"] is None


def test_r3_p1_2_stale_bucket_timestamp_never_masked_by_fresh_account_updated_at() -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    today_ms = now_ms - 60_000
    thirty_days_ago_ms = now_ms - 30 * 86_400_000
    soon_ms = now_ms + 3_600_000
    later_ms = now_ms + 86_400_000

    # Codex R2 fixture: weekly usage bucket stamped 30 days ago while account metadata was updated
    # today MUST set needs_refresh=True, snapshot_stale=True, healthy=False, and be excluded.
    stale_rl: dict[str, Any] = {
        "status": "ok",
        "weekly": {
            "usedPercent": 5,
            "resetsAt": soon_ms,
            "updatedAt": thirty_days_ago_ms,
        },
    }
    payload: dict[str, Any] = {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "acc-active",
                "accounts": [
                    {
                        "id": "acc-active",
                        "email": "act@example.com",
                        "providerAccountId": "p1",
                        "updatedAt": today_ms,
                    },
                    {
                        "id": "acc-stale-bucket",
                        "email": "stale@example.com",
                        "providerAccountId": "p2",
                        "updatedAt": today_ms,
                    },
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "updatedAt": today_ms,
                    "weekly": {"usedPercent": 15, "resetsAt": later_ms, "updatedAt": today_ms},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "acc-stale-bucket",
                        "rateLimits": stale_rl,
                    }
                ],
            },
        },
    }
    dec = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
    alt = next(c for c in dec["candidates"] if c["account_id"] == "acc-stale-bucket")
    assert alt["snapshot_stale"] is True
    assert alt["needs_refresh"] is True
    assert alt["healthy"] is False
    assert "snapshot_expired" in alt["telemetry_issues"]
    assert dec["needs_refresh"] is True
    assert dec["healthy_alternates_count"] == 0
    assert dec["needs_switch"] is False
    assert dec["recommended_target"] is None

    # Even when rateLimits.updatedAt is also today, a 30d-stale weekly bucket STILL fails closed.
    stale_rl["updatedAt"] = today_ms
    dec_rl_fresh = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
    assert dec_rl_fresh["needs_refresh"] is True
    assert dec_rl_fresh["healthy_alternates_count"] == 0
    assert dec_rl_fresh["recommended_target"] is None


def test_r3_p1_3_wrapper_negative_markers_not_erased_by_nested_null_or_ok() -> None:
    from scripts import orca_account_failover as failover

    now_ms = 1_800_000_000_000
    soon_ms = now_ms + 3_600_000
    later_ms = now_ms + 86_400_000

    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "wrapper_error_nested_null",
            {"error": "upstream refresh failed"},
            {"status": "ok", "error": None, "weekly": {"usedPercent": 5, "resetsAt": soon_ms}},
        ),
        (
            "wrapper_fk_nested_null",
            {"failureKind": "stale-token"},
            {
                "status": "ok",
                "failureKind": None,
                "weekly": {"usedPercent": 5, "resetsAt": soon_ms},
            },
        ),
        (
            "wrapper_status_error_nested_ok",
            {"status": "error"},
            {"status": "ok", "weekly": {"usedPercent": 5, "resetsAt": soon_ms}},
        ),
        (
            "wrapper_reauth_true_nested_false",
            {"needsReauth": True},
            {
                "status": "ok",
                "needsReauth": False,
                "weekly": {"usedPercent": 5, "resetsAt": soon_ms},
            },
        ),
        (
            "wrapper_auth_expired_nested_ok",
            {"authStatus": "expired"},
            {
                "status": "ok",
                "authStatus": "ok",
                "weekly": {"usedPercent": 5, "resetsAt": soon_ms},
            },
        ),
    ]

    for case_name, wrapper_fields, nested_rl in cases:
        payload = {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "acc-active",
                    "accounts": [
                        {"id": "acc-active", "email": "act@example.com", "providerAccountId": "p1"},
                        {"id": "acc-alt", "email": "alt@example.com", "providerAccountId": "p2"},
                    ],
                },
                "rateLimits": {
                    "codex": {
                        "status": "ok",
                        "weekly": {"usedPercent": 15, "resetsAt": later_ms},
                    },
                    "inactiveCodexAccounts": [
                        {
                            "accountId": "acc-alt",
                            **wrapper_fields,
                            "rateLimits": nested_rl,
                        }
                    ],
                },
            },
        }
        dec = failover.evaluate_agent_failover(payload, "codex", now_ms=now_ms)
        assert dec["healthy_alternates_count"] == 0, f"{case_name} marked unhealthy wrapper healthy"
        assert dec["needs_switch"] is False, f"{case_name} recommended unhealthy wrapper"
        assert dec["recommended_target"] is None


def test_r3_p1_4_dedicated_opener_used_unconditionally_ignoring_monkeypatched_urlopen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    urlopen_calls: list[Any] = []

    def _trap_urlopen(*args: Any, **kwargs: Any) -> Any:
        urlopen_calls.append((args, kwargs))
        raise AssertionError("global urllib.request.urlopen must NEVER be called by gateway probe")

    monkeypatch.setattr(urllib.request, "urlopen", _trap_urlopen)
    monkeypatch.setattr(failover.urllib.request, "urlopen", _trap_urlopen)

    ok_health = json.dumps({"status": "ok"}).encode("utf-8")
    ok_models = json.dumps(
        {"object": "list", "data": [{"id": "openai/gpt-5.4", "owned_by": "openai"}]}
    ).encode("utf-8")

    class _OkHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = ok_health if self.path == "/health" else ok_models
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv, base_url, thread = _start_loopback_http_server(_OkHandler)
    try:
        res = failover.probe_bifrost_health(base_url, timeout_s=2.0)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    assert urlopen_calls == []
    assert res["reachable"] is True
    assert res["healthy"] is True

    # Redirect must also still be refused by the dedicated opener even when urlopen is patched.
    class _RedirHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://192.0.2.1/off-loopback")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv_r, url_r, thread_r = _start_loopback_http_server(_RedirHandler)
    try:
        res_r = failover.probe_bifrost_health(url_r, timeout_s=2.0)
    finally:
        srv_r.shutdown()
        srv_r.server_close()
        thread_r.join(timeout=2.0)

    assert urlopen_calls == []
    assert res_r["error"] == "redirect_refused"
    assert res_r["healthy"] is False


def test_r3_p1_5_v1_manifest_replay_rebuilds_reset_descriptions_and_strips_canaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import orca_account_failover as failover

    email_canary = "replay.leak@secret-v1.example"
    key_canary = "-".join(["sk", "synthetic", "REPLAYCANARY123456"])
    valid_ts_ms = 1_800_003_600_000
    expected_iso = failover._format_utc_ms(valid_ts_ms)

    poisoned_v1 = tmp_path / "poisoned_v1_manifest.json"
    poisoned_v1.write_text(
        json.dumps(
            {
                "schema_version": "tier0.orca-account-failover.v1",
                "generated_at_utc": "2026-04-01T00:00:00+00:00",
                "threshold_pct": 82.0,
                "strategy": "pre-reset-drain",
                "include_fable": False,
                "agents": {
                    "codex": {
                        "agent": "codex",
                        "active_account_id": "c1",
                        "active_label": "safe@example.com",
                        "active_status": "ok",
                        "active_resets_at_ms": valid_ts_ms,
                        "active_resets_at_utc": expected_iso,
                        "active_reset_description": f"Cached {email_canary} {key_canary}",
                        "activeResetDescription": f"Camel {email_canary} {key_canary}",
                        "resetDescription": f"Legacy {email_canary} {key_canary}",
                        "needs_switch": False,
                        "candidates": [
                            {
                                "account_id": "c1",
                                "label": "safe@example.com",
                                "resets_at_ms": valid_ts_ms,
                                "resets_at_utc": expected_iso,
                                "reset_description": f"Cand1 {email_canary} {key_canary}",
                                "resetDescription": f"Cand1Camel {email_canary} {key_canary}",
                            },
                            {
                                "account_id": "c2",
                                "label": "ok***@example.com",
                                "resets_at_ms": None,
                                "reset_description": f"NoTs {email_canary} {key_canary}",
                            },
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def _missing_orca(_args: list[str]) -> dict[str, Any]:
        raise FileNotFoundError("orca-ide unavailable")

    monkeypatch.setattr(failover, "_run_orca_json", _missing_orca)
    rc_json = failover.main(
        [
            "--agent",
            "codex",
            "--no-gateway",
            "--json",
            "--manifest",
            str(poisoned_v1),
        ]
    )
    assert rc_json == 0
    json_out = capsys.readouterr().out
    parsed = json.loads(json_out)

    assert parsed["source"] == "cached_manifest_readonly"
    codex_dec = parsed["agents"]["codex"]
    assert codex_dec["active_reset_description"] == expected_iso
    assert codex_dec["activeResetDescription"] == expected_iso
    assert codex_dec["resetDescription"] == expected_iso
    assert codex_dec["candidates"][0]["reset_description"] == expected_iso
    assert codex_dec["candidates"][0]["resetDescription"] == expected_iso
    assert codex_dec["candidates"][1]["reset_description"] is None
    assert codex_dec["candidates"][1]["label"] == "ok***@example.com"
    for canary in (email_canary, key_canary, "secret-v1.example"):
        assert canary not in json_out


def test_r3_p1_6_and_p1_7_positive_owner_attribution_no_native_login_and_strict_model_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    health_ok = json.dumps({"status": "ok"}).encode("utf-8")

    def _probe_bifrost(rows: list[dict[str, Any]]) -> dict[str, Any]:
        body = json.dumps({"object": "list", "data": rows}).encode("utf-8")

        def _mock_open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
            if req.full_url.endswith("/health"):
                return _FakeOmniRouteHttpResponse(health_ok, status=200)
            return _FakeOmniRouteHttpResponse(body, status=200)

        monkeypatch.setattr(failover, "_gateway_open", _mock_open)
        return failover.probe_bifrost_health("http://127.0.0.1:8080")

    # P1-6a: Missing owned_by with openai/anthropic/ollama/vllm ID prefix MUST NOT infer readiness.
    no_owner = _probe_bifrost(
        [
            {"id": "openai/gpt-5"},
            {"id": "anthropic/claude-opus-4-6"},
            {"id": "ollama/qwen3-coder"},
            {"id": "vllm/deepseek-r1"},
        ]
    )
    assert no_owner["banked_openai_ready"] is False
    assert no_owner["banked_anthropic_ready"] is False
    assert no_owner["local_ollama_ready"] is False
    assert no_owner["local_vllm_ready"] is False
    assert no_owner["verified_paid_providers"] == []
    assert no_owner["local_self_hosted_providers"] == []
    assert no_owner["eligible_providers"] == []
    assert no_owner["healthy"] is False

    # P1-6b: Codex-only (and other native login/OAuth) catalogs MUST NOT set verified_paid_providers
    # or healthy=True.
    for native_owner in ("codex", "codex-app-server", "claude", "agy", "devin-cli-agentic"):
        native_only = _probe_bifrost([{"id": f"{native_owner}/model-1", "owned_by": native_owner}])
        assert native_only["verified_paid_providers"] == [], f"{native_owner} leaked into paid"
        assert native_only["eligible_providers"] == []
        assert native_only["healthy"] is False
        assert any(
            "native_login_identity_excluded_from_gateway" in w for w in native_only["warnings"]
        )

    # P1-7: Explicit non-model object discriminator MUST be rejected before counting or classifying.
    non_model = _probe_bifrost(
        [
            {"id": "openai/gpt-5", "owned_by": "openai", "object": "file"},
            {"id": "anthropic/claude-opus", "owned_by": "anthropic", "object": "list"},
            {"id": "openai/gpt-5.1", "owned_by": "openai", "object": ""},
            {"id": "openai/gpt-5.2", "owned_by": "openai", "object": 42},
            {"id": "openai/gpt-5.3", "owned_by": "openai", "object": "MODEL"},
        ]
    )
    assert non_model["total_models"] == 0
    assert non_model["invalid_model_rows"] == 5
    assert non_model["banked_openai_ready"] is False
    assert non_model["banked_anthropic_ready"] is False
    assert non_model["verified_paid_providers"] == []
    assert non_model["healthy"] is False

    # Explicit object="model" IS accepted.
    valid_model = _probe_bifrost([{"id": "openai/gpt-5", "owned_by": "openai", "object": "model"}])
    assert valid_model["total_models"] == 1
    assert valid_model["invalid_model_rows"] == 0
    assert valid_model["banked_openai_ready"] is True
    assert valid_model["verified_paid_providers"] == ["openai"]
    assert valid_model["healthy"] is True


def test_r3_p1_8_http_protocol_errors_caught_and_never_abort_native_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    secret_body = b"sk-synthetic-SECRETFRAGMENT999"
    orca_calls: list[list[str]] = []

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        return {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "c1",
                    "accounts": [{"id": "c1", "email": "ok@example.com"}],
                },
                "rateLimits": {"codex": {"status": "ok", "weekly": {"usedPercent": 10}}},
            },
        }

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)

    for exc_obj, expected_err in (
        (http.client.IncompleteRead(secret_body, 128), "incomplete_read"),
        (http.client.BadStatusLine("HTTP/1.1 500 SECRET"), "http_protocol_error"),
    ):
        orca_calls.clear()

        def _raise_http(_req: Any, *, timeout: float = 3.0, _e: Exception = exc_obj) -> Any:
            raise _e

        monkeypatch.setattr(failover, "_gateway_open", _raise_http)
        rep = failover.run_failover_check(
            agents=["codex"],
            probe_gateway=True,
            gateway_base_url="http://127.0.0.1:8080",
            now_ms=_FIXED_DEC_2026_NOW_MS,
        )
        assert orca_calls == [["account", "list"]]
        assert rep["agents"]["codex"]["active_account_id"] == "c1"
        assert rep["gateway"]["reachable"] is True
        assert rep["gateway"]["healthy"] is False
        assert rep["gateway"]["error"] == expected_err
        assert "SECRETFRAGMENT999" not in json.dumps(rep)
        assert "SECRET" not in json.dumps(rep)


def test_r3_p2_1_to_4_sized_reads_positive_health_env_fallback_and_sanitized_route_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    # P2-1: No-arg .read() response MUST be rejected with ZERO bytes read (no unbounded fallback).
    class _NoArgReader:
        status = 200

        def __init__(self) -> None:
            self.bytes_read = 0

        def read(self) -> bytes:
            data = b"x" * 32
            self.bytes_read += len(data)
            return data

        def __enter__(self) -> _NoArgReader:
            return self

        def __exit__(self, *_args: Any) -> bool:
            return False

    reader_direct = _NoArgReader()
    with pytest.raises(failover._UnsupportedBoundedReadError):
        failover._read_bounded_bytes(reader_direct, 8)
    assert reader_direct.bytes_read == 0

    reader_probe = _NoArgReader()
    monkeypatch.setattr(failover, "_gateway_open", lambda _req, *, timeout=3.0: reader_probe)
    res_noarg = failover.probe_omniroute_health("http://127.0.0.1:8080")
    assert reader_probe.bytes_read == 0
    assert res_noarg["reachable"] is True
    assert res_noarg["healthy"] is False
    assert res_noarg["error"] == "bounded_read_unsupported"

    # P2-2: HTTP 200 /health MUST require positive health body; starting/empty/unknown fail closed.
    valid_models = json.dumps(
        {"object": "list", "data": [{"id": "openai/gpt-5.4", "owned_by": "openai"}]}
    ).encode("utf-8")

    def _probe_health_body(health_body: bytes) -> dict[str, Any]:
        def _open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
            if req.full_url.endswith("/health"):
                return _FakeOmniRouteHttpResponse(health_body, status=200)
            return _FakeOmniRouteHttpResponse(valid_models, status=200)

        monkeypatch.setattr(failover, "_gateway_open", _open)
        return failover.probe_bifrost_health("http://127.0.0.1:8080")

    for bad_body in (
        b"",
        b"   ",
        b'{"status":"starting"}',
        b'{"status":"degraded"}',
        b'{"status":"unhealthy"}',
        b"{}",
        b"starting",
        b"<html>ok</html>",
    ):
        res_h = _probe_health_body(bad_body)
        assert res_h["health_endpoint_ok"] is False, f"body {bad_body!r} marked ok"
        assert res_h["healthy"] is False, f"body {bad_body!r} marked healthy"
        assert any("gateway_health_endpoint_unhealthy" in w for w in res_h["warnings"])

    for good_body in (
        b'{"status":"ok"}',
        b'{"status":"healthy"}',
        b'{"status":"READY"}',
        b'{"ok":true}',
        b'{"healthy":true}',
        b"ok",
        b"healthy",
    ):
        res_ok = _probe_health_body(good_body)
        assert res_ok["health_endpoint_ok"] is True, f"body {good_body!r} rejected"
        assert res_ok["healthy"] is True, f"body {good_body!r} unhealthy"

    # P2-3: Strict env fallback precedence:
    # CLI > BIFROST > NOESIS_GATEWAY > GATEWAY > OMNIROUTE > :20128.
    _clear_gateway_env(monkeypatch)
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:20128"
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "http://127.0.0.1:8123")
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:8123"
    monkeypatch.setenv("GATEWAY_BASE_URL", "http://127.0.0.1:8124")
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:8124"
    monkeypatch.setenv("NOESIS_GATEWAY_BASE_URL", "http://127.0.0.1:8125")
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:8125"
    monkeypatch.setenv("BIFROST_BASE_URL", "http://127.0.0.1:8126")
    assert failover._resolve_default_gateway_base_url() == "http://127.0.0.1:8126"

    # Verify CLI respects OMNIROUTE_BASE_URL fallback when Bifrost/Gateway env vars are unset.
    _clear_gateway_env(monkeypatch)
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "http://127.0.0.1:8123")
    seen_urls: list[str] = []

    def _capture_bifrost(url: str) -> dict[str, Any]:
        seen_urls.append(url)
        return failover._gateway_error_report(
            base_url=url, reachable=False, latency_ms=None, error="connection_failed"
        )

    monkeypatch.setattr(failover, "probe_bifrost_health", _capture_bifrost)
    monkeypatch.setattr(
        failover,
        "_run_orca_json",
        lambda _args: {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "c1",
                    "accounts": [{"id": "c1", "email": "ok@example.com"}],
                },
                "rateLimits": {"codex": {"status": "ok", "weekly": {"usedPercent": 10}}},
            },
        },
    )
    rc_omni_env = failover.main(["--agent", "codex", "--json", "--manifest", ""])
    assert rc_omni_env == 0
    assert seen_urls == ["http://127.0.0.1:8123"]

    # P2-4: select_sota_route_for_task_tier normalizes loopback origin and returns <refused> for
    # unvalidated / userinfo / query / off-loopback env URLs.
    _clear_gateway_env(monkeypatch)
    canary_pw = "_".join(["pw", "canary", "5544"])
    canary_q = "_".join(["q", "canary", "3322"])
    monkeypatch.setenv(
        "BIFROST_BASE_URL",
        f"http://admin:{canary_pw}@127.0.0.1:8080?token={canary_q}",
    )
    pol_refused = failover.select_sota_route_for_task_tier("trading-engine")
    assert pol_refused["gateway_default_url"] == "<refused>"
    dumped_pol = json.dumps(pol_refused)
    assert canary_pw not in dumped_pol
    assert canary_q not in dumped_pol

    monkeypatch.setenv("BIFROST_BASE_URL", "http://127.0.0.1:8123/")
    pol_norm = failover.select_sota_route_for_task_tier("trading-engine")
    assert pol_norm["gateway_default_url"] == "http://127.0.0.1:8123"
    _clear_gateway_env(monkeypatch)


# --- PR #247 R4: Codex R3 closure (WSL Bifrost :20129, P1-1, P1-2, P1-3, P2) ---


def test_r4_wsl_bifrost_20129_default_port_loopback_contract_unset_env_and_override(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wsl_default = "http://127.0.0.1:20128"
    override = "http://127.0.0.1:8123"

    # Unset-env isolation: passes even when the outer process exports BIFROST_BASE_URL.
    _clear_gateway_env(monkeypatch)
    fresh = _load_script_module("orca_account_failover_r4_port", "scripts/orca_account_failover.py")
    for default_attr in (
        "_LITERAL_DEFAULT_OMNIROUTE_BASE_URL",
        "_LITERAL_DEFAULT_BIFROST_BASE_URL",
        "DEFAULT_BIFROST_BASE_URL",
        "DEFAULT_GATEWAY_BASE_URL",
        "DEFAULT_OMNIROUTE_BASE_URL",
    ):
        assert getattr(fresh, default_attr) == wsl_default, default_attr
    assert fresh._resolve_default_gateway_base_url() == wsl_default
    route = fresh.select_sota_route_for_task_tier("trading-engine")
    assert route["gateway_default_url"] == wsl_default

    # The WSL default must not collide with Optuna Dashboard :8080 or dead Bifrost :20129.
    source = (REPO_ROOT / "scripts" / "orca_account_failover.py").read_text(encoding="utf-8")
    assert ":8080" not in source
    assert ":20129" not in source

    with pytest.raises(SystemExit) as help_exit:
        fresh.main(["--help"])
    assert help_exit.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert f"OMNIROUTE_BASE_URL -> {wsl_default}" in help_text
    assert "OmniRoute :20128" in help_text

    probed: list[str] = []

    def _capture_probe(url: str) -> dict[str, Any]:
        probed.append(url)
        return fresh._gateway_error_report(
            base_url=url, reachable=False, latency_ms=None, error="connection_failed"
        )

    monkeypatch.setattr(fresh, "probe_bifrost_health", _capture_probe)
    monkeypatch.setattr(
        fresh,
        "_run_orca_json",
        lambda _args: {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "c1",
                    "accounts": [{"id": "c1", "email": "ok@example.com"}],
                },
                "rateLimits": {"codex": {"status": "ok", "weekly": {"usedPercent": 10}}},
            },
        },
    )
    cli_args = ["--agent", "codex", "--json", "--manifest", ""]
    assert fresh.main(cli_args) == 0
    assert probed == [wsl_default]
    assert json.loads(capsys.readouterr().out)["gateway"]["base_url"] == wsl_default

    # BIFROST_BASE_URL overrides the literal default, and outranks every legacy env fallback.
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "http://127.0.0.1:8124")
    monkeypatch.setenv("BIFROST_BASE_URL", override)
    overridden = _load_script_module(
        "orca_account_failover_r4_port_override", "scripts/orca_account_failover.py"
    )
    assert overridden.DEFAULT_BIFROST_BASE_URL == "http://127.0.0.1:8123"
    assert overridden._LITERAL_DEFAULT_BIFROST_BASE_URL == "http://127.0.0.1:20128"
    assert fresh._resolve_default_gateway_base_url() == override
    probed.clear()
    assert fresh.main(cli_args) == 0
    assert probed == [override]
    capsys.readouterr()

    # An explicit CLI URL still wins over BIFROST_BASE_URL.
    probed.clear()
    assert fresh.main([*cli_args, "--gateway-url", "http://127.0.0.1:8125"]) == 0
    assert probed == ["http://127.0.0.1:8125"]
    capsys.readouterr()
    _clear_gateway_env(monkeypatch)
    assert fresh._resolve_default_gateway_base_url() == wsl_default


def _r4_codex_sooner_alternate_payload(
    now_ms: int,
    *,
    wrapper_fields: dict[str, Any] | None = None,
    nested_fields: dict[str, Any] | None = None,
    account_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Healthy active ``first`` plus an inactive ``second`` that resets sooner."""
    return {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "first",
                "accounts": [
                    {"id": "first", "email": "first@example.com", "providerAccountId": "p1"},
                    {
                        "id": "second",
                        "email": "second@example.com",
                        "providerAccountId": "p2",
                        **(account_fields or {}),
                    },
                ],
            },
            "rateLimits": {
                "codex": {
                    "status": "ok",
                    "weekly": {"usedPercent": 15, "resetsAt": now_ms + 86_400_000},
                },
                "inactiveCodexAccounts": [
                    {
                        "accountId": "second",
                        **(wrapper_fields or {}),
                        "rateLimits": {
                            "status": "ok",
                            "weekly": {"usedPercent": 5, "resetsAt": now_ms + 3_600_000},
                            **(nested_fields or {}),
                        },
                    }
                ],
            },
        },
    }


def _r4_nest(path: tuple[str, ...], value: Any) -> dict[str, Any]:
    doc: Any = value
    for key in reversed(path):
        doc = {key: doc}
    return cast(dict[str, Any], doc)


def test_r4_p1_1_populated_malformed_failure_kind_at_any_source_excludes_alternate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS

    # Control: without a failure marker the sooner-resetting alternate IS the drain target, so
    # every rejection below is caused by the malformed marker alone.
    control = failover.evaluate_agent_failover(
        _r4_codex_sooner_alternate_payload(now_ms), "codex", now_ms=now_ms
    )
    assert control["needs_switch"] is True
    assert control["switch_reason"] == "pre_reset_drain"
    assert control["recommended_target"] == "second"

    marker_sites: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("wrapper_fields", ("failureKind",)),
        ("wrapper_fields", ("failure_kind",)),
        ("wrapper_fields", ("usageMetadata", "failureKind")),
        ("wrapper_fields", ("usageMetadata", "failure_kind")),
        ("nested_fields", ("failureKind",)),
        ("nested_fields", ("failure_kind",)),
        ("nested_fields", ("usageMetadata", "failureKind")),
        ("nested_fields", ("usageMetadata", "failure_kind")),
        ("account_fields", ("failureKind",)),
        ("account_fields", ("failure_kind",)),
        ("account_fields", ("usageMetadata", "failureKind")),
        ("account_fields", ("usageMetadata", "failure_kind")),
    )
    malformed_values: tuple[Any, ...] = (
        {"code": "stale-token"},
        ["stale-token"],
        {},
        [],
        7,
        0,
        1.5,
        True,
        False,
        "",
        "   ",
        "\t\n",
        "stale token with spaces",
    )

    def _evaluate(**fields: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        dec = failover.evaluate_agent_failover(
            _r4_codex_sooner_alternate_payload(now_ms, **fields), "codex", now_ms=now_ms
        )
        alt = next(c for c in dec["candidates"] if c["account_id"] == "second")
        return dec, alt

    def _assert_alternate_rejected(dec: dict[str, Any], alt: dict[str, Any], ctx: str) -> None:
        assert alt["failure_kind"] == "invalid_failure_kind", ctx
        assert alt["healthy"] is False, ctx
        assert "invalid_failure_kind" in alt["telemetry_issues"], ctx
        assert dec["healthy_alternates_count"] == 0, ctx
        assert dec["needs_switch"] is False, ctx
        assert dec["switch_reason"] is None, ctx
        assert dec["recommended_target"] is None, ctx

    for slot, path in marker_sites:
        # An explicit null is "not populated": the alternate stays eligible.
        null_dec, null_alt = _evaluate(**{slot: _r4_nest(path, None)})
        assert null_alt["failure_kind"] == "", f"{slot}:{path} null"
        assert null_dec["recommended_target"] == "second", f"{slot}:{path} null"
        for value in malformed_values:
            dec, alt = _evaluate(**{slot: _r4_nest(path, value)})
            _assert_alternate_rejected(dec, alt, f"{slot}:{'.'.join(path)}={value!r}")

    # Codex R3 P1-1 exact case: structured usageMetadata.failureKind on the sooner alternate.
    structured = {"usageMetadata": {"failureKind": {"code": "stale-token"}}}
    exact_dec, exact_alt = _evaluate(nested_fields=structured)
    _assert_alternate_rejected(exact_dec, exact_alt, "codex_r3_exact")
    assert exact_alt["is_stale_token"] is False
    assert "stale-token" not in json.dumps(exact_alt)

    # A valid marker at one source never hides a malformed marker at another source.
    mixed_dec, mixed_alt = _evaluate(
        wrapper_fields={"failureKind": "rate-limited"}, nested_fields=structured
    )
    _assert_alternate_rejected(mixed_dec, mixed_alt, "valid_wrapper_plus_structured_nested")

    # A null wrapper marker never erases a populated blank nested marker during the merge.
    erased_dec, erased_alt = _evaluate(
        wrapper_fields={"usageMetadata": {"failureKind": None}},
        nested_fields={"usageMetadata": {"failureKind": ""}},
    )
    _assert_alternate_rejected(erased_dec, erased_alt, "null_wrapper_meta_plus_blank_nested_meta")

    # --apply never selects the malformed alternate: only the read-only account list call runs.
    orca_calls: list[list[str]] = []
    exact_payload = _r4_codex_sooner_alternate_payload(now_ms, nested_fields=structured)

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        return exact_payload

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    applied = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    assert orca_calls == [["account", "list"]]
    assert applied["agents"]["codex"]["switched"] is False
    assert applied["agents"]["codex"]["recommended_target"] is None

    # Antigravity shares the parser: nested and flat rate-limit rows both fail closed.
    def _agy_payload(second_row: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "result": {
                "antigravity": {
                    "activeAccountId": "agy-first",
                    "accounts": [
                        {"id": "agy-first", "email": "agy1@example.com"},
                        {"id": "agy-second", "email": "agy2@example.com"},
                    ],
                },
                "rateLimits": {
                    "antigravityAccounts": [
                        {
                            "accountId": "agy-first",
                            "rateLimits": {
                                "status": "ok",
                                "weekly": {"usedPercent": 15, "resetsAt": now_ms + 86_400_000},
                            },
                        },
                        {"accountId": "agy-second", **second_row},
                    ]
                },
            },
        }

    agy_usage: dict[str, Any] = {
        "status": "ok",
        "weekly": {"usedPercent": 5, "resetsAt": now_ms + 3_600_000},
    }
    agy_control = failover.evaluate_antigravity_health(
        _agy_payload({"rateLimits": agy_usage}), now_ms=now_ms
    )
    assert agy_control["recommended_target"] == "agy-second"
    agy_flat_control = failover.evaluate_antigravity_health(
        _agy_payload(dict(agy_usage)), now_ms=now_ms
    )
    assert agy_flat_control["recommended_target"] == "agy-second"
    for agy_case, second_row in (
        ("nested", {"rateLimits": {**agy_usage, **structured}}),
        ("flat", {**agy_usage, **structured}),
    ):
        agy_dec = failover.evaluate_antigravity_health(_agy_payload(second_row), now_ms=now_ms)
        agy_alt = next(c for c in agy_dec["candidates"] if c["account_id"] == "agy-second")
        _assert_alternate_rejected(agy_dec, agy_alt, f"antigravity_{agy_case}")


def _legacy_535c7eb_antigravity_v1_manifest(
    *,
    key_label: str,
    stale_label: str,
    raw_plan_type: str,
    raw_unit: str,
) -> dict[str, Any]:
    """Manifest exactly as the historical 535c7eb v1 writer stored two Antigravity accounts.

    That writer masked only ``@`` emails, so an account ``label`` without one was copied verbatim
    into ``active_label``, the candidate, ``stale_accounts`` and BOTH ``by_account`` summaries;
    ``plan_type`` and extra-usage ``unit`` were copied raw as well.
    """
    credits_ms = 1_800_090_000_000
    credits_utc = "2027-01-16T09:00:00+00:00"
    resets_ms = 1_800_003_600_000
    resets_utc = "2027-01-15T09:00:00+00:00"
    stale_entry = {
        "account_id": "agy-legacy-2",
        "label": stale_label,
        "status": "error",
        "failure_kind": "stale-token",
    }
    return {
        "schema_version": "tier0.orca-account-failover.v1",
        "generated_at_utc": "2026-04-01T00:00:00+00:00",
        "apply_requested": False,
        "threshold_pct": 82.0,
        "strategy": "pre-reset-drain",
        "include_fable": False,
        "stale_accounts": [{"agent": "antigravity", **stale_entry}],
        "reset_credits_total_available": 1,
        "pinned_workers_affected_agents": [],
        "agents": {
            "antigravity": {
                "agent": "antigravity",
                "strategy": "pre-reset-drain",
                "threshold_pct": 82.0,
                "active_account_id": "agy-legacy-1",
                "active_label": key_label,
                "active_status": "ok",
                "active_session_used_pct": None,
                "active_weekly_used_pct": 12.0,
                "active_fable_weekly_used_pct": None,
                "active_resets_at_ms": resets_ms,
                "active_resets_at_utc": resets_utc,
                "active_reset_description": None,
                "chat_uses_agy": False,
                "chat_agy_signed_out": False,
                "needs_switch": False,
                "switch_reason": None,
                "recommended_target": None,
                "healthy_alternates_count": 0,
                "stale_accounts": [dict(stale_entry)],
                "stale_accounts_count": 1,
                "reset_credits_summary": {
                    "total_available_count": 1,
                    "accounts_with_credits": 1,
                    "next_expires_at_ms": credits_ms,
                    "next_expires_at_utc": credits_utc,
                    "by_account": [
                        {
                            "account_id": "agy-legacy-1",
                            "label": key_label,
                            "available_count": 1,
                            "next_expires_at_ms": credits_ms,
                            "next_expires_at_utc": credits_utc,
                        }
                    ],
                },
                "extra_usage_summary": {
                    "enabled_accounts_count": 1,
                    "accounts_reporting": 2,
                    "by_account": [
                        {
                            "account_id": "agy-legacy-1",
                            "label": key_label,
                            "enabled": True,
                            "balance": 5.0,
                            "unit": "credits",
                            "currency_code": "USD",
                            "disabled_reason": None,
                            "spent": 1.0,
                            "spend_limit": 10.0,
                        },
                        {
                            "account_id": "agy-legacy-2",
                            "label": stale_label,
                            "enabled": False,
                            "balance": None,
                            "unit": raw_unit,
                            "currency_code": None,
                            "disabled_reason": None,
                            "spent": None,
                            "spend_limit": None,
                        },
                    ],
                },
                "pinned_worker_warning": {
                    "may_have_pinned_workers": False,
                    "previous_account_id": "agy-legacy-1",
                    "target_account_id": None,
                    "applied": False,
                    "reason": None,
                },
                "candidates": [
                    {
                        "account_id": "agy-legacy-1",
                        "label": key_label,
                        "plan_type": "pro",
                        "status": "ok",
                        "failure_kind": "",
                        "is_stale_token": False,
                        "session_used_pct": None,
                        "weekly_used_pct": 12.0,
                        "fable_weekly_used_pct": None,
                        "resets_at_ms": resets_ms,
                        "resets_at_utc": resets_utc,
                        "reset_description": None,
                        "reset_bucket": "weekly",
                        "rate_limit_reset_credits": {
                            "available_count": 1,
                            "total_earned_count": 1,
                            "next_expires_at_ms": credits_ms,
                            "next_expires_at_utc": credits_utc,
                        },
                        "extra_usage": {
                            "enabled": True,
                            "balance": 5.0,
                            "unit": "credits",
                            "currency_code": "USD",
                            "unlimited": False,
                            "disabled_reason": None,
                            "spent": 1.0,
                            "spend_limit": 10.0,
                            "spent_percent": None,
                            "resets_at_ms": None,
                            "resets_at_utc": None,
                        },
                        "is_active": True,
                        "needs_switch": False,
                        "healthy": True,
                    },
                    {
                        "account_id": "agy-legacy-2",
                        "label": stale_label,
                        "plan_type": raw_plan_type,
                        "status": "error",
                        "failure_kind": "stale-token",
                        "is_stale_token": True,
                        "session_used_pct": None,
                        "weekly_used_pct": None,
                        "fable_weekly_used_pct": None,
                        "resets_at_ms": None,
                        "resets_at_utc": None,
                        "reset_description": None,
                        "reset_bucket": None,
                        "rate_limit_reset_credits": None,
                        "extra_usage": {
                            "enabled": False,
                            "balance": None,
                            "unit": raw_unit,
                            "currency_code": None,
                            "unlimited": False,
                            "disabled_reason": None,
                            "spent": None,
                            "spend_limit": None,
                            "spent_percent": None,
                            "resets_at_ms": None,
                            "resets_at_utc": None,
                        },
                        "is_active": False,
                        "needs_switch": True,
                        "healthy": False,
                    },
                ],
                "switched": False,
                "switch_result": None,
            }
        },
    }


def test_r4_p1_2_legacy_535c7eb_v1_replay_scrubs_by_account_labels_in_both_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import orca_account_failover as failover

    key_label = "-".join(["sk", "synthetic", "LEGACYLABELCANARY2468"])
    stale_label = " ".join(["Shared", "Seat", "STALELABELCANARY1357"])
    raw_plan_type = "-".join(["sk", "synthetic", "PLANTYPECANARY8642"])
    raw_unit = " ".join(["credits", "UNITCANARY9753"])
    canaries = (
        key_label,
        "LEGACYLABELCANARY2468",
        "STALELABELCANARY1357",
        "PLANTYPECANARY8642",
        "UNITCANARY9753",
    )

    manifest_path = tmp_path / "legacy_535c7eb_v1_manifest.json"
    legacy_text = (
        json.dumps(
            _legacy_535c7eb_antigravity_v1_manifest(
                key_label=key_label,
                stale_label=stale_label,
                raw_plan_type=raw_plan_type,
                raw_unit=raw_unit,
            ),
            indent=2,
        )
        + "\n"
    )
    manifest_path.write_text(legacy_text, encoding="utf-8")
    # The fixture really carries the label at every legacy leak site, twice per summary pair.
    assert legacy_text.count(key_label) == 4
    assert legacy_text.count(stale_label) == 4

    def _missing_orca(_args: list[str]) -> dict[str, Any]:
        raise FileNotFoundError("orca-ide unavailable")

    monkeypatch.setattr(failover, "_run_orca_json", _missing_orca)
    replay_args = ["--agent", "antigravity", "--no-gateway", "--manifest", str(manifest_path)]

    # Missing-CLI --json replay.
    assert failover.main([*replay_args, "--json"]) == 0
    json_capture = capsys.readouterr()
    parsed = json.loads(json_capture.out)
    assert parsed["source"] == "cached_manifest_readonly"
    dec = parsed["agents"]["antigravity"]
    credit_rows = dec["reset_credits_summary"]["by_account"]
    extra_rows = dec["extra_usage_summary"]["by_account"]
    assert credit_rows[0]["label"] == ""
    assert extra_rows[0]["label"] == ""
    assert extra_rows[1]["label"] == ""
    assert dec["active_label"] == ""
    assert [cand["label"] for cand in dec["candidates"]] == ["", ""]
    assert dec["stale_accounts"][0]["label"] == ""
    assert parsed["stale_accounts"][0]["label"] == ""
    # Legacy raw enum-like strings get the live enum policy; safe values survive untouched.
    assert dec["candidates"][1]["plan_type"] == ""
    assert dec["candidates"][1]["extra_usage"]["unit"] is None
    assert extra_rows[1]["unit"] is None
    assert dec["candidates"][0]["plan_type"] == "pro"
    assert dec["candidates"][1]["failure_kind"] == "stale-token"
    assert dec["stale_accounts"][0]["failure_kind"] == "stale-token"
    assert dec["active_status"] == "ok"
    assert credit_rows[0]["account_id"] == "agy-legacy-1"
    assert credit_rows[0]["available_count"] == 1
    assert credit_rows[0]["next_expires_at_ms"] == 1_800_090_000_000
    assert credit_rows[0]["next_expires_at_utc"] == "2027-01-16T09:00:00+00:00"
    assert dec["reset_credits_summary"]["total_available_count"] == 1
    assert extra_rows[0]["enabled"] is True
    assert extra_rows[0]["unit"] == "credits"
    assert extra_rows[0]["currency_code"] == "USD"
    assert extra_rows[0]["balance"] == 5.0
    assert dec["extra_usage_summary"]["enabled_accounts_count"] == 1
    for canary in canaries:
        assert canary not in json_capture.out
        assert canary not in json_capture.err

    # Missing-CLI human replay.
    assert failover.main(replay_args) == 0
    human_capture = capsys.readouterr()
    assert "[antigravity]" in human_capture.out
    assert "source=cached_manifest_readonly(2026-04-01T00:00:00+00:00)" in human_capture.out
    assert "active=agy-legacy-1 ()" in human_capture.out
    assert "reset_credits=1 extra_enabled=1" in human_capture.out
    assert "[stale-token] antigravity: agy-legacy-2()" in human_capture.out
    for canary in canaries:
        assert canary not in human_capture.out
        assert canary not in human_capture.err

    # Replay is read-only: the legacy manifest on disk is never rewritten.
    assert manifest_path.read_text(encoding="utf-8") == legacy_text

    # The same label policy holds for every cached summary collection and nesting depth, keeps a
    # raw email masked exactly like active/candidate labels, and never mutates its input.
    poisoned: dict[str, Any] = {
        "active_label": key_label,
        "reset_credits_summary": {
            "label": key_label,
            "by_account": [
                {
                    "account_id": "a1",
                    "label": key_label,
                    "description": stale_label,
                    "nested": {"label": key_label, "rows": [{"label": stale_label}]},
                },
                key_label,
            ],
            "invalid_accounts": [
                {"account_id": "a1", "label": key_label, "invalid_fields": ["availableCount"]},
                [stale_label],
            ],
        },
        "extra_usage_summary": {
            "by_account": [
                {
                    "account_id": "a1",
                    "label": "legacy.owner@example.com",
                    "unit": raw_unit,
                    "currency_code": "USD",
                    "disabled_reason": raw_plan_type,
                    "resetDescription": stale_label,
                }
            ],
            "invalid_accounts": [{"account_id": "a1", "label": stale_label}],
        },
        "stale_snapshots": [{"account_id": "a1", "label": key_label, "updated_at_utc": raw_unit}],
        "stale_accounts": [
            {"account_id": "a1", "label": stale_label, "status": raw_plan_type},
            stale_label,
        ],
        "candidates": [
            {"account_id": "a1", "label": key_label, "status": raw_unit, "failure_kind": raw_unit}
        ],
    }
    poisoned_snapshot = json.dumps(poisoned, sort_keys=True)
    cleaned = failover._sanitize_cached_agent_decision(poisoned)
    cleaned_text = json.dumps(cleaned)
    for canary in canaries:
        assert canary not in cleaned_text
    assert "legacy.owner@example.com" not in cleaned_text
    assert json.dumps(poisoned, sort_keys=True) == poisoned_snapshot
    cleaned_credits = cleaned["reset_credits_summary"]
    assert cleaned_credits["label"] == ""
    assert len(cleaned_credits["by_account"]) == 1
    assert cleaned_credits["by_account"][0]["label"] == ""
    assert cleaned_credits["by_account"][0]["description"] is None
    assert cleaned_credits["by_account"][0]["nested"] == {"label": "", "rows": [{"label": ""}]}
    assert cleaned_credits["invalid_accounts"] == [
        {"account_id": "a1", "label": "", "invalid_fields": ["availableCount"]}
    ]
    cleaned_extra_row = cleaned["extra_usage_summary"]["by_account"][0]
    assert cleaned_extra_row["label"] == "le***@example.com"
    assert cleaned_extra_row["unit"] is None
    assert cleaned_extra_row["currency_code"] == "USD"
    assert cleaned_extra_row["disabled_reason"] is None
    assert cleaned_extra_row["resetDescription"] is None
    assert cleaned["extra_usage_summary"]["invalid_accounts"][0]["label"] == ""
    assert cleaned["stale_snapshots"] == [
        {"account_id": "a1", "label": "", "updated_at_utc": None, "updated_at_ms": None}
    ]
    assert cleaned["stale_accounts"] == [{"account_id": "a1", "label": "", "status": "unknown"}]
    assert cleaned["candidates"][0]["status"] == "unknown"
    assert cleaned["candidates"][0]["failure_kind"] == "invalid_failure_kind"
    assert cleaned["active_label"] == ""


def test_r4_p1_3_short_fixed_length_body_is_incomplete_read_and_never_certifies_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    assert failover.MAX_GATEWAY_RESPONSE_BYTES == 2 * 1024 * 1024
    cap = failover.MAX_GATEWAY_RESPONSE_BYTES

    ok_health = json.dumps({"status": "ok"}).encode("utf-8")
    models_80 = json.dumps(
        {"object": "list", "data": [{"id": "openai/gpt-5.4-truncated", "owned_by": "openai"}]},
        separators=(",", ":"),
    ).encode("utf-8")
    # 80 bytes of complete, decodable JSON that would certify a paid provider if accepted.
    assert len(models_80) == 80
    assert json.loads(models_80)["data"][0]["owned_by"] == "openai"

    def _with_loopback_server(
        *,
        health_advertised: int,
        models_advertised: int,
        action: Any,
    ) -> tuple[Any, list[str]]:
        seen_paths: list[str] = []

        class _FixedLengthHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                seen_paths.append(self.path)
                if self.path == "/health":
                    body, advertised = ok_health, health_advertised
                else:
                    body, advertised = models_80, models_advertised
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(advertised))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True

            def log_message(self, format: str, *args: Any) -> None:
                return None

        srv, base_url, thread = _start_loopback_http_server(_FixedLengthHandler)
        try:
            return action(base_url), seen_paths
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)

    # Control: the very same 80 bytes with honest framing DO certify the gateway.
    honest, honest_paths = _with_loopback_server(
        health_advertised=len(ok_health),
        models_advertised=80,
        action=lambda url: failover.probe_bifrost_health(url, timeout_s=2.0),
    )
    assert honest_paths == ["/health", "/v1/models"]
    assert honest["healthy"] is True
    assert honest["verified_paid_providers"] == ["openai"]
    assert honest["error"] is None

    # Codex R3 P1-3: Content-Length 88 on /v1/models, 80 bytes sent, connection closed.
    short_models, short_models_paths = _with_loopback_server(
        health_advertised=len(ok_health),
        models_advertised=88,
        action=lambda url: failover.probe_bifrost_health(url, timeout_s=2.0),
    )
    assert short_models_paths == ["/health", "/v1/models"]
    assert short_models["reachable"] is True
    assert short_models["healthy"] is False
    assert short_models["error"] == "incomplete_read"
    assert short_models["http_status"] == 200
    assert short_models["health_endpoint_ok"] is True
    assert short_models["verified_paid_providers"] == []
    assert short_models["eligible_providers"] == []
    assert short_models["banked_openai_ready"] is False
    assert short_models["total_models"] == 0

    # The same framing check guards /health, and a truncated /health stops before /v1/models.
    short_health, short_health_paths = _with_loopback_server(
        health_advertised=len(ok_health) + 8,
        models_advertised=80,
        action=lambda url: failover.probe_bifrost_health(url, timeout_s=2.0),
    )
    assert short_health_paths == ["/health"]
    assert short_health["reachable"] is True
    assert short_health["healthy"] is False
    assert short_health["error"] == "incomplete_read"
    assert short_health["health_endpoint_ok"] is False
    assert short_health["verified_paid_providers"] == []

    # Native failover still completes cleanly while the truncated gateway is reported unhealthy.
    now_ms = _FIXED_DEC_2026_NOW_MS
    orca_calls: list[list[str]] = []
    native_payload = _r4_codex_sooner_alternate_payload(now_ms)

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        return native_payload

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    report, report_paths = _with_loopback_server(
        health_advertised=len(ok_health),
        models_advertised=88,
        action=lambda url: failover.run_failover_check(
            agents=["codex"], probe_gateway=True, gateway_base_url=url, now_ms=now_ms
        ),
    )
    assert report_paths == ["/health", "/v1/models"]
    assert orca_calls == [["account", "list"]]
    assert report["gateway"]["reachable"] is True
    assert report["gateway"]["healthy"] is False
    assert report["gateway"]["error"] == "incomplete_read"
    assert report["gateway"]["verified_paid_providers"] == []
    assert report["omniroute"] == report["gateway"]
    native = report["agents"]["codex"]
    assert native["active_account_id"] == "first"
    assert native["active_status"] == "ok"
    assert native["needs_switch"] is True
    assert native["switch_reason"] == "pre_reset_drain"
    assert native["recommended_target"] == "second"
    assert native["switched"] is False

    # Header-level framing matrix through the private transport seam.
    class _DribbleResponse(_FakeOmniRouteHttpResponse):
        """Returns at most 7 bytes per sized read, like a slow socket."""

        def __init__(self, body: bytes, headers: Any) -> None:
            super().__init__(body, status=200, headers=headers)
            self.read_sizes: list[int] = []

        def read(self, amt: int = -1) -> bytes:
            self.read_sizes.append(amt)
            return super().read(min(amt, 7) if amt >= 0 else amt)

    opened: list[_DribbleResponse] = []

    def _probe_models_framing(headers: Any, body: bytes = models_80) -> dict[str, Any]:
        opened.clear()

        def _open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
            if req.full_url.endswith("/health"):
                return _FakeOmniRouteHttpResponse(ok_health, status=200)
            resp = _DribbleResponse(body, headers)
            opened.append(resp)
            return resp

        monkeypatch.setattr(failover, "_gateway_open", _open)
        return failover.probe_bifrost_health("http://127.0.0.1:20129")

    def _http_message(*content_lengths: str) -> http.client.HTTPMessage:
        msg = http.client.HTTPMessage()
        for value in content_lengths:
            msg.add_header("Content-Length", value)
        return msg

    # Complete bodies are assembled across many short sized reads, each bounded by the cap.
    for good_headers in (
        {"Content-Length": "80"},
        {"content-length": 80},
        {"Content-Length": "80, 80"},
        _http_message("80"),
        _http_message("80", "80"),
        {},
    ):
        res_good = _probe_models_framing(good_headers)
        assert res_good["healthy"] is True, f"{good_headers!r} rejected"
        assert res_good["verified_paid_providers"] == ["openai"]
        assert len(opened) == 1
        assert len(opened[0].read_sizes) > 2
        assert all(0 < size <= cap + 1 for size in opened[0].read_sizes)

    for short_headers in ({"Content-Length": "88"}, {"content-length": 81}, _http_message("88")):
        res_short = _probe_models_framing(short_headers)
        assert res_short["reachable"] is True
        assert res_short["healthy"] is False
        assert res_short["error"] == "incomplete_read", f"{short_headers!r}"
        assert res_short["verified_paid_providers"] == []

    for bad_headers in (
        _http_message("80", "88"),
        {"Content-Length": "80, 88"},
        {"Content-Length": "80,"},
        {"Content-Length": ["80", "88"]},
        {"Content-Length": "abc"},
        {"Content-Length": "-1"},
        {"Content-Length": "+80"},
        {"Content-Length": "80.0"},
        {"Content-Length": "0x50"},
        {"Content-Length": "8_0"},
        {"Content-Length": ""},
        {"Content-Length": "٨٠"},
        {"Content-Length": -80},
        {"Content-Length": True},
        {"Content-Length": 80.0},
        {"Content-Length": "9" * 20},
        {"Content-Length": "9" * 5000},
        {"Content-Length": "80", "Transfer-Encoding": "chunked"},
    ):
        res_bad = _probe_models_framing(bad_headers)
        assert res_bad["reachable"] is True, f"{bad_headers!r}"
        assert res_bad["healthy"] is False, f"{bad_headers!r}"
        assert res_bad["error"] == "http_protocol_error", f"{bad_headers!r}"
        assert res_bad["verified_paid_providers"] == []
        assert opened[0].read_sizes == [], f"{bad_headers!r} read a body despite bad framing"

    # A declared length above the 2 MiB cap is refused before a single body byte is read.
    res_over = _probe_models_framing({"Content-Length": str(cap + 1)})
    assert res_over["reachable"] is True
    assert res_over["healthy"] is False
    assert res_over["error"] == "response_too_large"
    assert opened[0].read_sizes == []

    # An undeclared oversized body still stops at cap + 1 bytes through sized reads only.
    oversized = _FakeOmniRouteHttpResponse(b"x" * (cap + 64), status=200)
    assert failover._read_bounded_bytes(oversized, cap) == (b"", True)
    assert oversized._offset == cap + 1
    with pytest.raises(http.client.IncompleteRead):
        failover._read_bounded_bytes(
            _FakeOmniRouteHttpResponse(models_80, headers={"Content-Length": "88"}), cap
        )


def test_r4_p2_explicit_null_object_discriminator_rejected_omitted_object_still_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import orca_account_failover as failover

    health_ok = json.dumps({"status": "ok"}).encode("utf-8")

    def _probe_catalog(catalog: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(catalog).encode("utf-8")

        def _mock_open(req: Any, *, timeout: float = 3.0) -> _FakeOmniRouteHttpResponse:
            if req.full_url.endswith("/health"):
                return _FakeOmniRouteHttpResponse(health_ok, status=200)
            return _FakeOmniRouteHttpResponse(body, status=200)

        monkeypatch.setattr(failover, "_gateway_open", _mock_open)
        return failover.probe_bifrost_health("http://127.0.0.1:20129")

    paid_row = {"id": "openai/gpt-5.4", "owned_by": "openai"}

    # Explicit null on a paid-owner model row: rejected before counting or certifying.
    null_row = _probe_catalog({"object": "list", "data": [{**paid_row, "object": None}]})
    assert null_row["reachable"] is True
    assert null_row["total_models"] == 0
    assert null_row["invalid_model_rows"] == 1
    assert null_row["healthy"] is False
    assert null_row["verified_paid_providers"] == []
    assert null_row["eligible_providers"] == []
    assert null_row["banked_openai_ready"] is False
    assert null_row["provider_model_counts"] == {}

    # Explicit null on the top-level catalog envelope: rejected cleanly as an invalid shape.
    null_envelope = _probe_catalog({"object": None, "data": [paid_row]})
    assert null_envelope["reachable"] is True
    assert null_envelope["healthy"] is False
    assert null_envelope["error"] == "invalid_catalog_shape"
    assert null_envelope["total_models"] == 0
    assert null_envelope["verified_paid_providers"] == []

    # Omitted discriminators stay compatible on the envelope, on the row, and on both.
    for compat_catalog in (
        {"object": "list", "data": [paid_row]},
        {"data": [{**paid_row, "object": "model"}]},
        {"data": [paid_row]},
    ):
        compat = _probe_catalog(compat_catalog)
        assert compat["error"] is None, f"{compat_catalog!r}"
        assert compat["total_models"] == 1, f"{compat_catalog!r}"
        assert compat["invalid_model_rows"] == 0, f"{compat_catalog!r}"
        assert compat["healthy"] is True, f"{compat_catalog!r}"
        assert compat["verified_paid_providers"] == ["openai"], f"{compat_catalog!r}"

    # A null row never poisons or hides a valid sibling row.
    mixed = _probe_catalog(
        {
            "object": "list",
            "data": [
                {"id": "anthropic/claude-opus-4-6", "owned_by": "anthropic", "object": None},
                paid_row,
            ],
        }
    )
    assert mixed["total_models"] == 1
    assert mixed["invalid_model_rows"] == 1
    assert mixed["verified_paid_providers"] == ["openai"]
    assert mixed["banked_anthropic_ready"] is False
    assert mixed["healthy"] is True


def _install_synthetic_orca_cli_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    list_payload: dict[str, Any],
    name: str = "fake_orca_cli.py",
) -> Path:
    """Write a native-CLI test double that serves list/select JSON and logs exact argv calls."""
    payload_file = tmp_path / f"{name}.list.json"
    calls_log = tmp_path / f"{name}.calls.jsonl"
    payload_file.write_text(json.dumps(list_payload), encoding="utf-8")
    calls_log.unlink(missing_ok=True)

    stub = tmp_path / name
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"payload_path = Path({str(payload_file)!r})\n"
        f"log_path = Path({str(calls_log)!r})\n"
        "argv = sys.argv[1:]\n"
        "with log_path.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(argv) + '\\n')\n"
        "if argv[:2] == ['account', 'list']:\n"
        "    print(payload_path.read_text(encoding='utf-8'))\n"
        "    raise SystemExit(0)\n"
        "if argv[:2] == ['account', 'select']:\n"
        "    print(json.dumps({'ok': True, 'result': {'selected': True}}))\n"
        "    raise SystemExit(0)\n"
        "print(json.dumps({'ok': False, 'error': 'unexpected_command'}))\n"
        "raise SystemExit(2)\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    monkeypatch.setenv("ORCA_CLI_COMMAND", str(stub))
    return calls_log


def _read_recorded_cli_calls(calls_log: Path) -> list[list[str]]:
    if not calls_log.is_file():
        return []
    return [
        cast(list[str], json.loads(line))
        for line in calls_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _r5_codex_reset_boundary_payload(
    now_ms: int,
    *,
    active_rl: dict[str, Any],
    alt_rl: dict[str, Any] | None = None,
    alt_resets_at_ms: int | None = None,
) -> dict[str, Any]:
    effective_alt_rl = (
        dict(alt_rl)
        if alt_rl is not None
        else {
            "status": "ok",
            "updatedAt": now_ms - 30_000,
            "weekly": {
                "usedPercent": 10,
                "resetsAt": (
                    alt_resets_at_ms if alt_resets_at_ms is not None else now_ms + 10 * 86_400_000
                ),
            },
        }
    )
    return {
        "ok": True,
        "result": {
            "codex": {
                "activeAccountId": "first",
                "accounts": [
                    {"id": "first", "email": "first@example.com", "providerAccountId": "p1"},
                    {"id": "second", "email": "second@example.com", "providerAccountId": "p2"},
                ],
            },
            "rateLimits": {
                "codex": dict(active_rl),
                "inactiveCodexAccounts": [
                    {
                        "accountId": "second",
                        "rateLimits": effective_alt_rl,
                    }
                ],
            },
        },
    }


def test_r5_p1_sentinel_367_expired_weekly_withholds_select_and_requires_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sentinel 367 e4195: 84% weekly (-90s sample, -60s reset) must keep active & skip select."""
    import time

    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS
    # Test both pre-reset-drain (even with a sooner-resetting healthy alternate!) and lowest-usage.
    for strategy, alt_reset_ms in (
        ("pre-reset-drain", now_ms + 3_600_000),
        ("pre-reset-drain", now_ms + 10 * 86_400_000),
        ("lowest-usage", now_ms + 3_600_000),
    ):
        payload = _r5_codex_reset_boundary_payload(
            now_ms,
            active_rl={
                "status": "ok",
                "updatedAt": now_ms - 90_000,
                "weekly": {
                    "usedPercent": 84,
                    "resetsAt": now_ms - 60_000,
                },
            },
            alt_resets_at_ms=alt_reset_ms,
        )
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path,
            monkeypatch,
            list_payload=payload,
            name=f"orca_sentinel_{strategy}_{alt_reset_ms}.py",
        )
        manifest_path = tmp_path / f"manifest_{strategy}_{alt_reset_ms}.json"
        report = failover.run_failover_check(
            agents=["codex"],
            apply=True,
            manifest_path=manifest_path,
            probe_gateway=False,
            strategy=strategy,
            now_ms=now_ms,
        )
        dec = report["agents"]["codex"]
        active_cand = next(c for c in dec["candidates"] if c["account_id"] == "first")
        alt_cand = next(c for c in dec["candidates"] if c["account_id"] == "second")

        assert active_cand["reset_window_expired"] is True
        assert active_cand["needs_refresh"] is True
        assert active_cand["needs_switch"] is False
        assert "expired_reset_window" in active_cand["telemetry_issues"]
        assert alt_cand["healthy"] is True
        assert dec["healthy_alternates_count"] == 1
        assert dec["needs_refresh"] is True
        assert dec["needs_switch"] is False
        assert dec["switch_reason"] is None
        assert dec["recommended_target"] is None
        assert dec["switched"] is False
        assert dec["switch_result"] is None
        assert dec["pinned_worker_warning"]["may_have_pinned_workers"] is False
        assert _read_recorded_cli_calls(calls_log) == [["account", "list", "--json"]]

    # End-to-end CLI main() entry point in --apply mode (JSON + human output) via native CLI double.
    wall_now_ms = round(time.time() * 1000.0)
    cli_payload = _r5_codex_reset_boundary_payload(
        wall_now_ms,
        active_rl={
            "status": "ok",
            "updatedAt": wall_now_ms - 90_000,
            "weekly": {
                "usedPercent": 84,
                "resetsAt": wall_now_ms - 60_000,
            },
        },
        alt_resets_at_ms=wall_now_ms + 3_600_000,
    )
    cli_calls_log = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=cli_payload, name="orca_sentinel_main.py"
    )
    cli_manifest = tmp_path / "cli_sentinel_manifest.json"
    rc_json = failover.main(
        [
            "--agent",
            "codex",
            "--apply",
            "--no-gateway",
            "--json",
            "--manifest",
            str(cli_manifest),
        ]
    )
    assert rc_json == 0
    json_out = json.loads(capsys.readouterr().out)
    cli_dec = json_out["agents"]["codex"]
    assert cli_dec["needs_refresh"] is True
    assert cli_dec["needs_switch"] is False
    assert cli_dec["switch_reason"] is None
    assert cli_dec["recommended_target"] is None
    assert cli_dec["switched"] is False
    assert _read_recorded_cli_calls(cli_calls_log) == [["account", "list", "--json"]]

    cli_calls_log.unlink()
    rc_human = failover.main(
        [
            "--agent",
            "codex",
            "--apply",
            "--no-gateway",
            "--manifest",
            str(cli_manifest),
        ]
    )
    assert rc_human == 0
    human_out = capsys.readouterr().out
    assert "action=KEEP" in human_out
    assert "SWITCHED->" not in human_out
    assert "RECOMMEND->" not in human_out
    assert _read_recorded_cli_calls(cli_calls_log) == [["account", "list", "--json"]]


def test_r5_p1_reset_boundary_exact_at_and_just_after_withhold_same_old_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the same -90s 84% sample, exact-at-reset and just-after-reset withhold selection."""
    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS
    old_obs_ms = now_ms - 90_000

    for label, resets_at_ms in (
        ("exact_at_reset", now_ms),
        ("just_after_1ms", now_ms - 1),
        ("just_after_1s", now_ms - 1_000),
        ("sentinel_60s_after", now_ms - 60_000),
    ):
        payload = _r5_codex_reset_boundary_payload(
            now_ms,
            active_rl={
                "status": "ok",
                "updatedAt": old_obs_ms,
                "weekly": {
                    "usedPercent": 84,
                    "resetsAt": resets_at_ms,
                },
            },
            alt_resets_at_ms=now_ms + 3_600_000,
        )
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_boundary_{label}.py"
        )
        report = failover.run_failover_check(
            agents=["codex"],
            apply=True,
            probe_gateway=False,
            now_ms=now_ms,
        )
        dec = report["agents"]["codex"]
        active_cand = next(c for c in dec["candidates"] if c["account_id"] == "first")
        assert active_cand["reset_window_expired"] is True, label
        assert active_cand["needs_refresh"] is True, label
        assert dec["needs_refresh"] is True, label
        assert dec["needs_switch"] is False, label
        assert dec["switch_reason"] is None, label
        assert dec["recommended_target"] is None, label
        assert dec["switched"] is False, label
        assert dec["healthy_alternates_count"] == 1, label
        assert _read_recorded_cli_calls(calls_log) == [["account", "list", "--json"]], label


def test_r5_p1_per_bucket_expired_watermark_withheld_and_no_pre_reset_drain_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-bucket validity withholds expired buckets, blocks pre-reset leak, keeps eligibility."""
    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS

    # 1. Expired weekly 84% + fresh current-period session at 81.9% (<82% threshold) -> KEEP.
    sub_threshold_session = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "ok",
            "weekly": {
                "usedPercent": 84,
                "resetsAt": now_ms - 60_000,
                "updatedAt": now_ms - 90_000,
            },
            "session": {
                "usedPercent": 81.9,
                "resetsAt": now_ms + 3_600_000,
                "updatedAt": now_ms - 15_000,
            },
        },
        alt_resets_at_ms=now_ms + 3_600_000,
    )
    calls_sub = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=sub_threshold_session, name="orca_sub_session.py"
    )
    rep_sub = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_sub = rep_sub["agents"]["codex"]
    assert dec_sub["needs_refresh"] is True
    assert dec_sub["needs_switch"] is False
    assert dec_sub["switch_reason"] is None
    assert dec_sub["recommended_target"] is None
    assert dec_sub["switched"] is False
    assert _read_recorded_cli_calls(calls_sub) == [["account", "list", "--json"]]

    # 2. Fresh future low weekly (20%) + expired high session (84%) -> per-bucket expiry catches
    #    session, sets reset_window_expired/needs_refresh, and withholds select.
    expired_session_only = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "ok",
            "weekly": {
                "usedPercent": 20,
                "resetsAt": now_ms + 7 * 86_400_000,
                "updatedAt": now_ms - 15_000,
            },
            "session": {
                "usedPercent": 84,
                "resetsAt": now_ms - 60_000,
                "updatedAt": now_ms - 90_000,
            },
        },
        alt_resets_at_ms=now_ms + 10 * 86_400_000,
    )
    calls_exp_sess = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=expired_session_only, name="orca_exp_sess.py"
    )
    rep_exp_sess = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_exp_sess = rep_exp_sess["agents"]["codex"]
    act_exp_sess = next(c for c in dec_exp_sess["candidates"] if c["account_id"] == "first")
    assert act_exp_sess["reset_window_expired"] is True
    assert "expired_reset_window" in act_exp_sess["telemetry_issues"]
    assert dec_exp_sess["needs_refresh"] is True
    assert dec_exp_sess["needs_switch"] is False
    assert dec_exp_sess["switch_reason"] is None
    assert dec_exp_sess["recommended_target"] is None
    assert dec_exp_sess["switched"] is False
    assert _read_recorded_cli_calls(calls_exp_sess) == [["account", "list", "--json"]]

    # 3. Expired low weekly (4%) with sooner-resetting healthy alternate MUST NOT trigger
    #    pre_reset_drain before the expired active window is refreshed.
    expired_low_active = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "ok",
            "updatedAt": now_ms - 90_000,
            "weekly": {
                "usedPercent": 4,
                "resetsAt": now_ms - 60_000,
            },
        },
        alt_resets_at_ms=now_ms + 3_600_000,
    )
    calls_low = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=expired_low_active, name="orca_exp_low.py"
    )
    rep_low = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_low = rep_low["agents"]["codex"]
    assert dec_low["needs_refresh"] is True
    assert dec_low["needs_switch"] is False
    assert dec_low["switch_reason"] is None
    assert dec_low["recommended_target"] is None
    assert dec_low["switched"] is False
    assert _read_recorded_cli_calls(calls_low) == [["account", "list", "--json"]]

    # 4. 30d-stale + expired weekly paired with an independently fresh high session (84%) STILL
    #    triggers watermark_threshold from the fresh session bucket.
    stale_weekly_fresh_session = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "ok",
            "weekly": {
                "usedPercent": 84,
                "resetsAt": now_ms - 60_000,
                "updatedAt": now_ms - 30 * 86_400_000,
            },
            "session": {
                "usedPercent": 84,
                "resetsAt": now_ms + 3_600_000,
                "updatedAt": now_ms - 15_000,
            },
        },
        alt_resets_at_ms=now_ms + 10 * 86_400_000,
    )
    calls_stale_mix = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=stale_weekly_fresh_session, name="orca_stale_mix.py"
    )
    rep_stale_mix = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_stale_mix = rep_stale_mix["agents"]["codex"]
    assert dec_stale_mix["needs_refresh"] is True
    assert dec_stale_mix["needs_switch"] is True
    assert dec_stale_mix["switch_reason"] == "watermark_threshold"
    assert dec_stale_mix["recommended_target"] == "second"
    assert dec_stale_mix["switched"] is True
    assert _read_recorded_cli_calls(calls_stale_mix) == [
        ["account", "list", "--json"],
        ["account", "select", "--agent", "codex", "--account", "second", "--json"],
    ]

    # 5. Eligibility preserved: an alternate whose only observation is an expired 84% weekly bucket
    #    stays healthy=False and is never selected when active genuinely fails.
    expired_over_alt = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "error",
            "usageMetadata": {"failureKind": "rate-limited"},
        },
        alt_rl={
            "status": "ok",
            "updatedAt": now_ms - 90_000,
            "weekly": {
                "usedPercent": 84,
                "resetsAt": now_ms - 60_000,
            },
        },
    )
    calls_alt_exp = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=expired_over_alt, name="orca_alt_exp.py"
    )
    rep_alt_exp = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_alt_exp = rep_alt_exp["agents"]["codex"]
    alt_cand = next(c for c in dec_alt_exp["candidates"] if c["account_id"] == "second")
    assert alt_cand["healthy"] is False
    assert alt_cand["reset_window_expired"] is True
    assert dec_alt_exp["healthy_alternates_count"] == 0
    assert dec_alt_exp["needs_switch"] is True
    assert dec_alt_exp["switch_reason"] == "rate_limited"
    assert dec_alt_exp["recommended_target"] is None
    assert dec_alt_exp["switched"] is False
    assert _read_recorded_cli_calls(calls_alt_exp) == [["account", "list", "--json"]]


def test_r5_p1_control_just_before_reset_current_period_high_and_post_reset_4pct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Controls: pre-reset & current-period >=82% switch; post-reset 4% & 81.9% keep active."""
    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS
    old_obs_ms = now_ms - 90_000

    # 1. Just before reset (+1s and +1ms) with the exact same -90s 84% observation -> SWITCH.
    for label, resets_at_ms in (
        ("just_before_1s", now_ms + 1_000),
        ("just_before_1ms", now_ms + 1),
    ):
        payload = _r5_codex_reset_boundary_payload(
            now_ms,
            active_rl={
                "status": "ok",
                "updatedAt": old_obs_ms,
                "weekly": {"usedPercent": 84, "resetsAt": resets_at_ms},
            },
            alt_resets_at_ms=now_ms + 10 * 86_400_000,
        )
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_{label}.py"
        )
        rep = failover.run_failover_check(
            agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
        )
        dec = rep["agents"]["codex"]
        active_cand = next(c for c in dec["candidates"] if c["account_id"] == "first")
        assert active_cand["reset_window_expired"] is False, label
        assert dec["needs_refresh"] is False, label
        assert dec["needs_switch"] is True, label
        assert dec["switch_reason"] == "watermark_threshold", label
        assert dec["recommended_target"] == "second", label
        assert dec["switched"] is True, label
        assert _read_recorded_cli_calls(calls_log) == [
            ["account", "list", "--json"],
            ["account", "select", "--agent", "codex", "--account", "second", "--json"],
        ], label

    # 2. Fresh post-reset 4% reading -> KEEP active account, no refresh, list-only.
    post_reset_4 = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "ok",
            "updatedAt": now_ms - 5_000,
            "weekly": {"usedPercent": 4, "resetsAt": now_ms + 7 * 86_400_000},
        },
        alt_resets_at_ms=now_ms + 10 * 86_400_000,
    )
    calls_4 = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=post_reset_4, name="orca_post_reset_4.py"
    )
    rep_4 = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_4 = rep_4["agents"]["codex"]
    assert dec_4["needs_refresh"] is False
    assert dec_4["needs_switch"] is False
    assert dec_4["switch_reason"] is None
    assert dec_4["recommended_target"] is None
    assert dec_4["switched"] is False
    assert _read_recorded_cli_calls(calls_4) == [["account", "list", "--json"]]

    # 3. Current-period high observations (84% and exact 82.0% threshold) -> SWITCH; 81.9% -> KEEP.
    for pct, expect_switch in ((84.0, True), (82.0, True), (81.9, False)):
        payload = _r5_codex_reset_boundary_payload(
            now_ms,
            active_rl={
                "status": "ok",
                "updatedAt": now_ms - 30_000,
                "weekly": {"usedPercent": pct, "resetsAt": now_ms + 7 * 86_400_000},
            },
            alt_resets_at_ms=now_ms + 10 * 86_400_000,
        )
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_curr_{pct}.py"
        )
        rep = failover.run_failover_check(
            agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
        )
        dec = rep["agents"]["codex"]
        assert dec["needs_refresh"] is False, pct
        assert dec["needs_switch"] is expect_switch, pct
        assert dec["switch_reason"] == ("watermark_threshold" if expect_switch else None), pct
        assert dec["recommended_target"] == ("second" if expect_switch else None), pct
        assert dec["switched"] is expect_switch, pct
        expected_calls = (
            [
                ["account", "list", "--json"],
                ["account", "select", "--agent", "codex", "--account", "second", "--json"],
            ]
            if expect_switch
            else [["account", "list", "--json"]]
        )
        assert _read_recorded_cli_calls(calls_log) == expected_calls, pct


def test_r5_p1_control_independent_fresh_other_bucket_threshold_still_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: expired weekly 84% does not suppress an independently fresh >=82% session bucket."""
    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS
    for session_pct in (82.0, 84.0):
        payload = _r5_codex_reset_boundary_payload(
            now_ms,
            active_rl={
                "status": "ok",
                "weekly": {
                    "usedPercent": 84,
                    "resetsAt": now_ms - 60_000,
                    "updatedAt": now_ms - 90_000,
                },
                "session": {
                    "usedPercent": session_pct,
                    "resetsAt": now_ms + 3_600_000,
                    "updatedAt": now_ms - 15_000,
                },
            },
            alt_resets_at_ms=now_ms + 10 * 86_400_000,
        )
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_other_bucket_{session_pct}.py"
        )
        rep = failover.run_failover_check(
            agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
        )
        dec = rep["agents"]["codex"]
        active_cand = next(c for c in dec["candidates"] if c["account_id"] == "first")
        assert active_cand["reset_window_expired"] is True, session_pct
        assert dec["needs_refresh"] is True, session_pct
        assert dec["needs_switch"] is True, session_pct
        assert dec["switch_reason"] == "watermark_threshold", session_pct
        assert dec["recommended_target"] == "second", session_pct
        assert dec["switched"] is True, session_pct
        assert _read_recorded_cli_calls(calls_log) == [
            ["account", "list", "--json"],
            ["account", "select", "--agent", "codex", "--account", "second", "--json"],
        ], session_pct


def test_r5_p1_control_explicit_provider_failure_telemetry_still_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control: explicit provider-declared failure telemetry still switches to healthy alt."""
    from scripts import orca_account_failover as failover

    now_ms = _FIXED_DEC_2026_NOW_MS

    for failure_kind, expected_reason in (
        ("rate-limited", "rate_limited"),
        ("stale-token", "stale_token"),
        ("delegated-refresh-required", "delegated_refresh_required"),
    ):
        # Synthetic payload through the real CLI adapter carrying both an expired weekly bucket
        # and explicit provider-declared failure telemetry in its supported production shape.
        payload = _r5_codex_reset_boundary_payload(
            now_ms,
            active_rl={
                "status": "error",
                "updatedAt": now_ms - 90_000,
                "usageMetadata": {"failureKind": failure_kind},
                "weekly": {
                    "usedPercent": 84,
                    "resetsAt": now_ms - 60_000,
                },
            },
            alt_resets_at_ms=now_ms + 10 * 86_400_000,
        )
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_fail_{failure_kind}.py"
        )
        rep = failover.run_failover_check(
            agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
        )
        dec = rep["agents"]["codex"]
        assert dec["needs_refresh"] is True, failure_kind
        assert dec["needs_switch"] is True, failure_kind
        assert dec["switch_reason"] == expected_reason, failure_kind
        assert dec["recommended_target"] == "second", failure_kind
        assert dec["switched"] is True, failure_kind
        assert dec["switch_result"] == {"target_account_id": "second", "ok": True}, failure_kind
        assert _read_recorded_cli_calls(calls_log) == [
            ["account", "list", "--json"],
            ["account", "select", "--agent", "codex", "--account", "second", "--json"],
        ], failure_kind

    # Without any healthy eligible alternate, explicit failure records the reason and never selects.
    no_healthy_alt_payload = _r5_codex_reset_boundary_payload(
        now_ms,
        active_rl={
            "status": "error",
            "usageMetadata": {"failureKind": "rate-limited"},
        },
        alt_rl={
            "status": "ok",
            "updatedAt": now_ms - 30_000,
            "weekly": {"usedPercent": 95, "resetsAt": now_ms + 10 * 86_400_000},
        },
    )
    calls_no_alt = _install_synthetic_orca_cli_adapter(
        tmp_path, monkeypatch, list_payload=no_healthy_alt_payload, name="orca_fail_no_alt.py"
    )
    rep_no_alt = failover.run_failover_check(
        agents=["codex"], apply=True, probe_gateway=False, now_ms=now_ms
    )
    dec_no_alt = rep_no_alt["agents"]["codex"]
    assert dec_no_alt["needs_switch"] is True
    assert dec_no_alt["switch_reason"] == "rate_limited"
    assert dec_no_alt["healthy_alternates_count"] == 0
    assert dec_no_alt["recommended_target"] is None
    assert dec_no_alt["switched"] is False
    assert _read_recorded_cli_calls(calls_no_alt) == [["account", "list", "--json"]]


_S379_NOW_MS = _FIXED_DEC_2026_NOW_MS
_S379_HOUR_MS = 3_600_000
_S379_DAY_MS = 86_400_000
_S379_CAPTURED_AT_MS = _S379_NOW_MS - 72 * _S379_HOUR_MS
_S379_FRESH_MS = _S379_NOW_MS - 1_000
_S379_LIST_CALL = ["account", "list", "--json"]
_S379_SELECT_CALL = ["account", "select", "--agent", "codex", "--account", "second", "--json"]
_S379_SWITCH = (True, True, "watermark_threshold", "second")
_S379_HOLD = (True, False, None, None)

_S379_UNDATED_WEEKLY_84: dict[str, Any] = {
    "usedPercent": 84,
    "resetsAt": _S379_NOW_MS + _S379_DAY_MS,
}
_S379_OLD_SESSION_RESET_ELAPSED: dict[str, Any] = {
    "usedPercent": 4,
    "resetsAt": _S379_CAPTURED_AT_MS + _S379_HOUR_MS,
    "updatedAt": _S379_CAPTURED_AT_MS,
}
_S379_OLD_SESSION_RESET_AHEAD: dict[str, Any] = {
    "usedPercent": 4,
    "resetsAt": _S379_NOW_MS + _S379_HOUR_MS,
    "updatedAt": _S379_CAPTURED_AT_MS,
}
_S379_RATE_LIMITED: dict[str, Any] = {
    "status": "error",
    "usageMetadata": {"failureKind": "rate-limited"},
}


def _s379_partial_quota_payload(
    *,
    weekly: dict[str, Any],
    session: dict[str, Any],
    active_extra: dict[str, Any] | None = None,
    account_extra: dict[str, Any] | None = None,
    rate_root_extra: dict[str, Any] | None = None,
    alt_resets_at_ms: int = _S379_NOW_MS + 10 * _S379_DAY_MS,
    with_alternate: bool = True,
) -> dict[str, Any]:
    """Codex list payload: partial active telemetry plus a freshly observed healthy alternate."""
    payload = _r5_codex_reset_boundary_payload(
        _S379_NOW_MS,
        active_rl={
            "status": "ok",
            "weekly": dict(weekly),
            "session": dict(session),
            **(active_extra or {}),
        },
        alt_rl={
            "status": "ok",
            "updatedAt": _S379_FRESH_MS,
            "weekly": {"usedPercent": 10, "resetsAt": alt_resets_at_ms},
        },
    )
    result = payload["result"]
    result["codex"]["accounts"][0].update(account_extra or {})
    result["rateLimits"].update(rate_root_extra or {})
    if not with_alternate:
        result["codex"]["accounts"].pop()
        result["rateLimits"]["inactiveCodexAccounts"].clear()
    return payload


def _s379_observe_all_paths(
    failover: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    payload: dict[str, Any],
    strategy: str,
) -> tuple[
    list[tuple[str, dict[str, Any], list[list[str]]]],
    dict[str, tuple[str, list[list[str]]]],
]:
    """Drive the evaluator, run_failover_check and CLI main (dry-run and apply) at a fixed clock.

    Returns ``(path, codex decision, recorded native argv calls)`` per JSON path, and the human
    CLI output with its recorded calls per mode. Every native call goes to the synthetic adapter.
    """
    now_ms = _S379_NOW_MS
    monkeypatch.setattr(failover.time, "time", lambda: now_ms / 1000.0)
    observed: list[tuple[str, dict[str, Any], list[list[str]]]] = [
        (
            "evaluate",
            failover.evaluate_agent_failover(payload, "codex", strategy=strategy, now_ms=now_ms),
            [],
        )
    ]
    human: dict[str, tuple[str, list[list[str]]]] = {}
    for apply in (False, True):
        mode = "apply" if apply else "dry_run"
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_s379_check_{mode}.py"
        )
        report = failover.run_failover_check(
            agents=["codex"],
            apply=apply,
            manifest_path=tmp_path / f"s379_check_{mode}.json",
            probe_gateway=False,
            strategy=strategy,
            now_ms=now_ms,
        )
        observed.append(
            (f"check_{mode}", report["agents"]["codex"], _read_recorded_cli_calls(calls_log))
        )

        argv = ["--agent", "codex", "--no-gateway", "--strategy", strategy]
        argv += ["--manifest", str(tmp_path / f"s379_main_{mode}.json")]
        if apply:
            argv.append("--apply")
        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_s379_main_{mode}.py"
        )
        capsys.readouterr()
        assert failover.main([*argv, "--json"]) == 0
        json_run = capsys.readouterr()
        assert json_run.err == ""
        doc = json.loads(json_run.out)
        assert doc["evaluated_at_ms"] == now_ms
        assert doc["apply_requested"] is apply
        observed.append(
            (f"main_{mode}", doc["agents"]["codex"], _read_recorded_cli_calls(calls_log))
        )

        calls_log = _install_synthetic_orca_cli_adapter(
            tmp_path, monkeypatch, list_payload=payload, name=f"orca_s379_human_{mode}.py"
        )
        assert failover.main(argv) == 0
        human_run = capsys.readouterr()
        assert human_run.err == ""
        human[mode] = (human_run.out, _read_recorded_cli_calls(calls_log))
    return observed, human


def _s379_assert_all_paths(
    observed: list[tuple[str, dict[str, Any], list[list[str]]]],
    human: dict[str, tuple[str, list[list[str]]]],
    *,
    expect: tuple[bool, bool, str | None, str | None],
) -> None:
    """Every path agrees on the decision; only an applied positive decision selects, once."""
    needs_refresh, needs_switch, switch_reason, target = expect
    list_only = [_S379_LIST_CALL]
    list_then_select = [_S379_LIST_CALL, _S379_SELECT_CALL]
    for path, dec, calls in observed:
        assert dec["needs_refresh"] is needs_refresh, path
        assert dec["needs_switch"] is needs_switch, path
        assert dec["switch_reason"] == switch_reason, path
        assert dec["recommended_target"] == target, path
        expect_select = path.endswith("apply") and target is not None
        assert dec["switched"] is expect_select, path
        assert dec["switch_result"] == (
            {"target_account_id": "second", "ok": True} if expect_select else None
        ), path
        if path == "evaluate":
            assert calls == [], path
        else:
            assert calls == (list_then_select if expect_select else list_only), path

    reason_suffix = f" reason={switch_reason}" if switch_reason else ""
    dry_out, dry_calls = human["dry_run"]
    apply_out, apply_calls = human["apply"]
    assert dry_calls == list_only
    assert "SWITCHED->" not in dry_out
    if target is None:
        assert apply_calls == list_only
        for out in (dry_out, apply_out):
            assert f"action=KEEP{reason_suffix}" in out
            assert "SWITCHED->" not in out
            assert "RECOMMEND->" not in out
    else:
        assert apply_calls == list_then_select
        assert f"action=RECOMMEND->{target}{reason_suffix}" in dry_out
        assert f"action=SWITCHED->{target}{reason_suffix}" in apply_out


@pytest.mark.parametrize(
    ("strategy", "alt_resets_at_ms"),
    [
        pytest.param("pre-reset-drain", _S379_NOW_MS + _S379_HOUR_MS, id="drain_sooner_alt"),
        pytest.param("lowest-usage", _S379_NOW_MS + 10 * _S379_DAY_MS, id="lowest_usage"),
    ],
)
@pytest.mark.parametrize(
    ("shape", "expect_reset_window_expired"),
    [
        pytest.param(
            {"weekly": _S379_UNDATED_WEEKLY_84, "session": _S379_OLD_SESSION_RESET_ELAPSED},
            True,
            id="session_reset_elapsed",
        ),
        pytest.param(
            {"weekly": _S379_UNDATED_WEEKLY_84, "session": _S379_OLD_SESSION_RESET_AHEAD},
            False,
            id="both_resets_ahead",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": {
                    "monthly": {
                        "usedPercent": 10,
                        "resetsAt": _S379_NOW_MS + 20 * _S379_DAY_MS,
                        "updatedAt": _S379_FRESH_MS,
                    }
                },
            },
            False,
            id="fresh_sibling_bucket_timestamp",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "account_extra": {"updatedAt": _S379_FRESH_MS},
            },
            False,
            id="fresh_account_metadata_timestamp",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "rate_root_extra": {"updatedAt": _S379_FRESH_MS},
            },
            False,
            id="fresh_root_metadata_timestamp",
        ),
        pytest.param(
            {
                "weekly": {
                    "usedPercent": 4,
                    "resetsAt": _S379_NOW_MS + _S379_DAY_MS,
                    "updatedAt": _S379_CAPTURED_AT_MS,
                },
                "session": {"usedPercent": 84, "resetsAt": _S379_NOW_MS + _S379_HOUR_MS},
            },
            False,
            id="mirrored_undated_high_session",
        ),
    ],
)
def test_r6_p1_sentinel_379_known_old_snapshot_undated_high_bucket_holds_for_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shape: dict[str, Any],
    expect_reset_window_expired: bool,
    strategy: str,
    alt_resets_at_ms: int,
) -> None:
    """Sentinel 379 e4544: a 72h-old snapshot cannot promote an undated 84% bucket to a select.

    The only observation time is on a sibling bucket and is three times the 24h maximum age, so
    the high bucket needs a refresh. A fresh sibling-bucket timestamp, or fresh account/root
    metadata, does not date the high bucket either.
    """
    from scripts import orca_account_failover as failover

    assert failover.DEFAULT_MAX_SNAPSHOT_AGE_S == 86_400.0
    payload = _s379_partial_quota_payload(**shape, alt_resets_at_ms=alt_resets_at_ms)
    observed, human = _s379_observe_all_paths(
        failover, tmp_path, monkeypatch, capsys, payload=payload, strategy=strategy
    )
    _s379_assert_all_paths(observed, human, expect=_S379_HOLD)
    for path, dec, _calls in observed:
        active_cand = next(c for c in dec["candidates"] if c["account_id"] == "first")
        alt_cand = next(c for c in dec["candidates"] if c["account_id"] == "second")
        assert active_cand["snapshot_stale"] is True, path
        assert active_cand["needs_refresh"] is True, path
        assert active_cand["needs_switch"] is False, path
        assert active_cand["healthy"] is False, path
        assert "snapshot_expired" in active_cand["telemetry_issues"], path
        assert active_cand["reset_window_expired"] is expect_reset_window_expired, path
        assert (
            "expired_reset_window" in active_cand["telemetry_issues"]
        ) is expect_reset_window_expired, path
        assert alt_cand["healthy"] is True, path
        assert alt_cand["needs_refresh"] is False, path
        assert dec["healthy_alternates_count"] == 1, path
        assert dec["pinned_worker_warning"]["may_have_pinned_workers"] is False, path


@pytest.mark.parametrize(
    ("shape", "expect"),
    [
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_ELAPSED,
                "active_extra": {"updatedAt": _S379_CAPTURED_AT_MS},
            },
            _S379_HOLD,
            id="stale_shared_timestamp_session_reset_elapsed",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": {"updatedAt": _S379_CAPTURED_AT_MS},
            },
            _S379_HOLD,
            id="stale_shared_timestamp_both_resets_ahead",
        ),
        pytest.param(
            {
                "weekly": {**_S379_UNDATED_WEEKLY_84, "updatedAt": _S379_FRESH_MS},
                "session": _S379_OLD_SESSION_RESET_ELAPSED,
            },
            _S379_SWITCH,
            id="fresh_weekly_timestamp_session_reset_elapsed",
        ),
        pytest.param(
            {
                "weekly": {**_S379_UNDATED_WEEKLY_84, "updatedAt": _S379_FRESH_MS},
                "session": _S379_OLD_SESSION_RESET_AHEAD,
            },
            _S379_SWITCH,
            id="fresh_weekly_timestamp_both_resets_ahead",
        ),
        pytest.param(
            {
                "weekly": {
                    **_S379_UNDATED_WEEKLY_84,
                    "usedPercent": 82.0,
                    "updatedAt": _S379_FRESH_MS,
                },
                "session": _S379_OLD_SESSION_RESET_AHEAD,
            },
            _S379_SWITCH,
            id="fresh_weekly_timestamp_at_82",
        ),
        pytest.param(
            {
                "weekly": {
                    **_S379_UNDATED_WEEKLY_84,
                    "usedPercent": 81.9,
                    "updatedAt": _S379_FRESH_MS,
                },
                "session": _S379_OLD_SESSION_RESET_AHEAD,
            },
            _S379_HOLD,
            id="fresh_weekly_timestamp_below_82",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_ELAPSED,
                "active_extra": {"updatedAt": _S379_FRESH_MS},
            },
            _S379_SWITCH,
            id="fresh_shared_timestamp_session_reset_elapsed",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": {"updatedAt": _S379_FRESH_MS},
            },
            _S379_SWITCH,
            id="fresh_shared_timestamp_both_resets_ahead",
        ),
        pytest.param(
            {
                "weekly": {**_S379_UNDATED_WEEKLY_84, "usedPercent": 82.0},
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": {"updatedAt": _S379_FRESH_MS},
            },
            _S379_SWITCH,
            id="fresh_shared_timestamp_at_82",
        ),
        pytest.param(
            {
                "weekly": {**_S379_UNDATED_WEEKLY_84, "usedPercent": 81.9},
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": {"updatedAt": _S379_FRESH_MS},
            },
            _S379_HOLD,
            id="fresh_shared_timestamp_below_82",
        ),
        pytest.param(
            {
                "weekly": {
                    "usedPercent": 4,
                    "resetsAt": _S379_NOW_MS + _S379_DAY_MS,
                    "updatedAt": _S379_CAPTURED_AT_MS,
                },
                "session": {
                    "usedPercent": 84,
                    "resetsAt": _S379_NOW_MS + _S379_HOUR_MS,
                    "updatedAt": _S379_FRESH_MS,
                },
            },
            _S379_SWITCH,
            id="mirrored_fresh_dated_high_session",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": {
                    "usedPercent": 4,
                    "resetsAt": _S379_NOW_MS + _S379_HOUR_MS,
                    "updatedAt": _S379_FRESH_MS,
                },
            },
            (False, True, "watermark_threshold", "second"),
            id="no_old_timestamp_fresh_sibling_only",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": {"usedPercent": 4, "resetsAt": _S379_NOW_MS + _S379_HOUR_MS},
            },
            (False, True, "watermark_threshold", "second"),
            id="no_timestamp_anywhere",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": _S379_RATE_LIMITED,
            },
            (True, True, "rate_limited", "second"),
            id="native_failure_with_alternate",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": {**_S379_RATE_LIMITED, "updatedAt": _S379_FRESH_MS},
            },
            (True, True, "rate_limited", "second"),
            id="native_failure_fresh_shared_timestamp_with_alternate",
        ),
        pytest.param(
            {
                "weekly": _S379_UNDATED_WEEKLY_84,
                "session": _S379_OLD_SESSION_RESET_AHEAD,
                "active_extra": _S379_RATE_LIMITED,
                "with_alternate": False,
            },
            (True, True, "rate_limited", None),
            id="native_failure_without_alternate",
        ),
    ],
)
def test_r6_p1_sentinel_379_controls_dated_buckets_and_native_failures_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shape: dict[str, Any],
    expect: tuple[bool, bool, str | None, str | None],
) -> None:
    """Controls around the Sentinel 379 hold: every row keeps the frozen-head decision.

    A stale shared timestamp holds. A fresh timestamp on the high bucket, or a fresh shared
    usage timestamp covering it, still permits the threshold switch at and above 82%. With no
    old timestamp anywhere an undated bucket is still read as current. An explicit native
    failure switches when an alternate exists and never selects without one.
    """
    from scripts import orca_account_failover as failover

    payload = _s379_partial_quota_payload(**shape)
    observed, human = _s379_observe_all_paths(
        failover, tmp_path, monkeypatch, capsys, payload=payload, strategy="pre-reset-drain"
    )
    _s379_assert_all_paths(observed, human, expect=expect)


def test_active_storage_mountinfo_controls_docker_up_and_prod_sync(tmp_path: Path) -> None:
    """Paired docker-up / docker-restart / ibkr-up / prod-sync mountinfo controls (Sentinel 590).

    Proves:
    (a) valid ext4 passes exit 0 (including sibling-prefix 9p mount & native nested tmpfs),
    (b) redirected manifests root rejects exit 1 (symlink & mountinfo 9p),
    (c) redirected source/docker Compose config dir rejects exit 1 (symlink & mountinfo 9p),
    (d) nested manifests/paper_farm_ui 9p mount (and arbitrary nested cifs/symlink) rejects exit 1,
    (e) redirected state/dagster_home rejects exit 1 (symlink & mountinfo 9p).
    """
    if os.name == "nt":
        pytest.skip("POSIX mountinfo storage guards apply to Linux/WSL2 recipes")

    just_exe = shutil.which("just")
    mise_bin = shutil.which("mise")
    if just_exe and "mise/shims" in just_exe and mise_bin:
        which_proc = subprocess.run(  # noqa: S603
            [mise_bin, "which", "just"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if which_proc.returncode == 0 and which_proc.stdout.strip():
            just_exe = which_proc.stdout.strip()
    git_exe = shutil.which("git")
    assert just_exe is not None, "just executable is required"
    assert git_exe is not None, "git executable is required"

    shim_bin = tmp_path / "shim-bin"
    shim_bin.mkdir()
    docker_log = tmp_path / "docker.log"
    docker_shim = shim_bin / "docker"
    docker_shim.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "DOCKER_OK:%s\\n" "${{TIER0_DATA_ROOT:-}}" >> "{docker_log}"\n',
        encoding="utf-8",
    )
    docker_shim.chmod(0o755)
    ss_shim = shim_bin / "ss"
    ss_shim.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    ss_shim.chmod(0o755)

    def _git(cwd: Path, *args: str) -> str:
        res = subprocess.run(  # noqa: S603
            [git_exe, *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"git {args}: {res.stdout}\n{res.stderr}"
        return res.stdout.strip()

    origin_bare = tmp_path / "origin.git"
    seed_repo = tmp_path / "seed"
    source_ext4 = tmp_path / "source-ext4"
    source_docker_sym = tmp_path / "source-docker-sym"
    source_docker_mnt = tmp_path / "source-docker-mnt"

    _git(tmp_path, "init", "--bare", "-b", "main", str(origin_bare))
    _git(tmp_path, "clone", str(origin_bare), str(seed_repo))
    _git(seed_repo, "config", "user.email", "test@example.com")
    _git(seed_repo, "config", "user.name", "Test")
    (seed_repo / "src" / "tier0_sota").mkdir(parents=True)
    shutil.copyfile(
        REPO_ROOT / "src" / "tier0_sota" / "risk.py",
        seed_repo / "src" / "tier0_sota" / "risk.py",
    )
    (seed_repo / "docker").mkdir(parents=True)
    (seed_repo / "docker" / "compose.sota.yml").write_text("services: {}\n", encoding="utf-8")
    (seed_repo / "marker.txt").write_text("commit-A\n", encoding="utf-8")
    _git(seed_repo, "add", ".")
    _git(seed_repo, "commit", "-m", "commit A")
    _git(seed_repo, "push", "-u", "origin", "main")
    sha_a = _git(seed_repo, "rev-parse", "HEAD")

    _git(tmp_path, "clone", "-b", "main", str(origin_bare), str(source_ext4))
    _git(tmp_path, "clone", "-b", "main", str(origin_bare), str(source_docker_sym))
    _git(tmp_path, "clone", "-b", "main", str(origin_bare), str(source_docker_mnt))
    shutil.rmtree(source_docker_sym / "docker")
    (source_docker_sym / "docker").symlink_to("/mnt/z/noesis/docker")

    # Advance origin/main to commit B so any bypassed prod-sync guard would fetch/advance HEAD.
    (seed_repo / "marker.txt").write_text("commit-B\n", encoding="utf-8")
    _git(seed_repo, "add", "marker.txt")
    _git(seed_repo, "commit", "-m", "commit B")
    _git(seed_repo, "push", "origin", "main")
    sha_b = _git(seed_repo, "rev-parse", "HEAD")
    assert sha_b != sha_a

    valid_data = tmp_path / "data-ext4"
    (valid_data / "manifests" / "paper_farm_ui").mkdir(parents=True)
    valid_state = tmp_path / "state-ext4"
    (valid_state / "dagster_home").mkdir(parents=True)
    valid_home = tmp_path / "home-ext4"
    valid_home.mkdir()

    # Symlink-redirected fixture trees
    sym_manifests_data = tmp_path / "data-sym-manifests"
    sym_manifests_data.mkdir()
    (sym_manifests_data / "manifests").symlink_to("/mnt/z/sota-data/manifests")

    sym_ui_data = tmp_path / "data-sym-ui"
    (sym_ui_data / "manifests").mkdir(parents=True)
    (sym_ui_data / "manifests" / "paper_farm_ui").symlink_to(
        "/mnt/z/sota-data/manifests/paper_farm_ui"
    )

    sym_dagster_state = tmp_path / "state-sym-dagster"
    sym_dagster_state.mkdir()
    (sym_dagster_state / "dagster_home").symlink_to("/mnt/z/tier0-sota-state/dagster_home")

    # Mountinfo-redirected fixture trees (pure directories whose mountinfo entries are non-native)
    mnt_manifests_data = tmp_path / "data-mnt-manifests"
    (mnt_manifests_data / "manifests").mkdir(parents=True)

    mnt_ui_data = tmp_path / "data-mnt-ui"
    (mnt_ui_data / "manifests" / "paper_farm_ui").mkdir(parents=True)

    mnt_cifs_data = tmp_path / "data-mnt-cifs"
    (mnt_cifs_data / "manifests" / "custom_nested_cifs").mkdir(parents=True)

    mnt_dagster_state = tmp_path / "state-mnt-dagster"
    (mnt_dagster_state / "dagster_home").mkdir(parents=True)

    mountinfo_path = tmp_path / "mountinfo"
    mountinfo_path.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        "45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw\n"
        # Sibling prefix & native nested tmpfs must NOT false-reject valid_data.
        f"46 22 0:39 / {valid_data}-cold-mirror rw,noatime - 9p drvfs rw\n"
        f"47 22 0:40 / {valid_data}/manifests/ephemeral_tmpfs rw,noatime - tmpfs tmpfs rw\n"
        # Non-native nested / redirected mounts.
        f"48 22 0:39 / {mnt_manifests_data}/manifests rw,noatime - 9p drvfs rw\n"
        f"49 22 0:39 / {source_docker_mnt}/docker rw,noatime - 9p drvfs rw\n"
        f"50 22 0:39 / {mnt_ui_data}/manifests/paper_farm_ui rw,noatime - 9p drvfs rw\n"
        f"51 22 0:41 / {mnt_cifs_data}/manifests/custom_nested_cifs "
        "rw,noatime - cifs //nas/share rw\n"
        f"52 22 0:39 / {mnt_dagster_state}/dagster_home rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )

    base_env = {
        "PATH": f"{shim_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(valid_home),
        "TIER0_REPO_ROOT": str(source_ext4),
        "TIER0_STATE_ROOT": str(valid_state),
        "TIER0_DATA_ROOT": str(valid_data),
        "TIER0_MOUNTINFO_PATH": str(mountinfo_path),
    }

    def _run_just(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [just_exe, "--no-dotenv", *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # (a) Valid ext4 passes exit 0 across docker-up, docker-restart, ibkr-up, and prod-sync dry-run.
    for compose_args in (["docker-up"], ["docker-restart", "dagster-webserver"], ["ibkr-up"]):
        docker_log.unlink(missing_ok=True)
        ok_proc = _run_just(compose_args, base_env)
        assert ok_proc.returncode == 0, f"{compose_args}: {ok_proc.stdout}\n{ok_proc.stderr}"
        assert docker_log.is_file() and f"DOCKER_OK:{valid_data}" in docker_log.read_text("utf-8")

    ok_sync = _run_just(["prod-sync", str(source_ext4), "dry-run"], base_env)
    assert ok_sync.returncode == 0, ok_sync.stdout + ok_sync.stderr
    assert "PROD_SYNC_DRY_RUN_OK=1" in ok_sync.stdout
    assert _git(source_ext4, "rev-parse", "HEAD") == sha_a
    assert not (valid_state / "prod_sync_last_applied_sha").exists()

    # (b)-(e) Redirected / nested non-native mounts reject exit 1 across compose & prod-sync.
    rejected_controls: tuple[tuple[str, Path, dict[str, str], bool], ...] = (
        (
            "b_redirected_manifests_symlink",
            source_ext4,
            {**base_env, "TIER0_DATA_ROOT": str(sym_manifests_data)},
            False,
        ),
        (
            "b_redirected_manifests_mount",
            source_ext4,
            {**base_env, "TIER0_DATA_ROOT": str(mnt_manifests_data)},
            True,
        ),
        (
            "c_redirected_source_docker_symlink",
            source_docker_sym,
            {**base_env, "TIER0_REPO_ROOT": str(source_docker_sym)},
            True,
        ),
        (
            "c_redirected_source_docker_mount",
            source_docker_mnt,
            {**base_env, "TIER0_REPO_ROOT": str(source_docker_mnt)},
            True,
        ),
        (
            "d_nested_paper_farm_ui_9p_mount",
            source_ext4,
            {**base_env, "TIER0_DATA_ROOT": str(mnt_ui_data)},
            True,
        ),
        (
            "d_nested_paper_farm_ui_symlink",
            source_ext4,
            {**base_env, "TIER0_DATA_ROOT": str(sym_ui_data)},
            True,
        ),
        (
            "d_nested_arbitrary_cifs_mount",
            source_ext4,
            {**base_env, "TIER0_DATA_ROOT": str(mnt_cifs_data)},
            True,
        ),
        (
            "e_redirected_dagster_home_symlink",
            source_ext4,
            {**base_env, "TIER0_STATE_ROOT": str(sym_dagster_state)},
            False,
        ),
        (
            "e_redirected_dagster_home_mount",
            source_ext4,
            {**base_env, "TIER0_STATE_ROOT": str(mnt_dagster_state)},
            False,
        ),
    )

    for label, sync_repo, bad_env, check_ibkr in rejected_controls:
        compose_targets: list[list[str]] = [
            ["docker-up"],
            ["docker-restart", "dagster-webserver"],
        ]
        if check_ibkr:
            compose_targets.append(["ibkr-up"])
        for recipe_args in compose_targets:
            docker_log.unlink(missing_ok=True)
            bad_proc = _run_just(recipe_args, bad_env)
            assert bad_proc.returncode == 1, f"{recipe_args} accepted {label}: {bad_proc.stderr}"
            assert "FAIL-CLOSED" in bad_proc.stderr, f"{recipe_args} {label}: {bad_proc.stderr}"
            assert not docker_log.exists(), f"{recipe_args} invoked docker for {label}"

        for mode in ("dry-run", "apply"):
            bad_sync = _run_just(["prod-sync", str(sync_repo), mode], bad_env)
            assert bad_sync.returncode == 1, f"prod-sync {mode} accepted {label}: {bad_sync.stderr}"
            assert "PROD_SYNC_DRY_RUN_OK=1" not in bad_sync.stdout
            assert "FAIL-CLOSED" in bad_sync.stderr, f"prod-sync {mode} {label}: {bad_sync.stderr}"
            assert _git(sync_repo, "rev-parse", "HEAD") == sha_a
            state_dir = Path(bad_env["TIER0_STATE_ROOT"])
            assert not (state_dir / "prod_sync_last_applied_sha").exists()
        if sync_repo in (source_docker_sym, source_docker_mnt):
            # Confirm git fetch never ran on rejected source/docker repos.
            assert _git(sync_repo, "rev-parse", "origin/main") == sha_a
